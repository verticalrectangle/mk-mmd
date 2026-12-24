//! mk's solvers: hair, ears, tails and skirts ([`strands_solve`]), hanging cords ([`cable`]), worn straps ([`strap`],
//! [`strapfit`]) and hands on props ([`grip`]).
//!
//! A chain of particles is serial in time and small: a graphics card, which steps thousands of such solves as fast as
//! one, took 38.6 s over five that the processor does in about 3. So everything here runs on the processor, solves and
//! what is independent inside them side by side on its threads, four or eight numbers at once in each.

pub mod cable;
pub mod geom;
pub mod grip;
mod simd;
pub mod strands_cpu;
pub mod strands_setup;
pub mod strands_solve;
pub mod strap;
pub mod strapfit;
mod team;
pub mod wind;
