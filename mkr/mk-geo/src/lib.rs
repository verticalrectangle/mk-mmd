//! Shell geometry for props and models: sweeps, lofts, lathes, panels, subdivision, bevels, cuts.
//!
//! [`Mesh`] is the mesh of props; `shell` holds its forms (the Python's `core/shell.py`), `probe` the ray casts. [`geo`] is the
//! model maker's own polygon mesh and toolkit (the Python's `model/geo.py`), kept in its module: the two share names.

pub mod bevel;
pub mod boolean;
pub mod field;
pub mod finish;
pub mod geo;
pub mod mesh;
pub mod num;
pub mod plane;
pub mod poly;
pub mod probe;
pub mod shell;
pub mod solid;
pub mod subdiv;

pub use finish::{Stored, finish};
pub use mesh::{EPS, Mesh, merge};
pub use poly::Poly;
pub use probe::Probe;
pub use shell::*;
pub use solid::{Gap as SolidGap, Near, Solid};
