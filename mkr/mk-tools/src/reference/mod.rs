//! `mk ref`: how real people move in reference clips, turned into performance parameters; reference photos and footage.
//!
//! Clips are found and fetched ([`pexels`], [`store`]), followed frame by frame ([`watch`], [`see`], [`camera`], kept as
//! [`track`]), measured ([`measure`]: [`face`], [`body`]) and read as parameters ([`recommend`]).

pub mod body;
pub mod camera;
pub mod cmd;
pub mod cutout;
pub mod dsp;
pub mod face;
pub mod footage;
pub mod matte;
pub mod measure;
pub mod models;
pub mod pexels;
pub mod photos;
pub mod recommend;
pub mod sam;
pub mod see;
pub mod sheet;
pub mod store;
pub mod track;
pub mod watch;
pub mod web;
