//! mk post on the GPU (docs/design.md: Post). `mkr-post serve --setup FILE` finishes one output's frames: per frame a
//! JSON job on stdin (job::Job: the cut's frame or a picture a Python worker made, the frame effects still to draw, the
//! screen type, the keep mask, its own grade when a breathing palette mixes it; or a frame Python finished, handed on as
//! it is), per frame a record on stdout in the jobs' order: the clip index (u32 LE), the darkest luma of the graded
//! picture (f32 LE) and the w * h * 3 bytes the encoder takes; with `--stats FD` the bytes alone on stdout (the encoder's
//! own pipe) and the index and luma on FD.
//! mkmmd/postgpu.py drives it; every kernel follows the numpy / OpenCV code of mkmmd.post, mkmmd.framefx and
//! mkmmd.core.screentype.
//!
//! As a library, on a device a renderer made and keeps (gpu::Gpu::from_device, with gpu::Gpu::limits and
//! gpu::Gpu::features; the renderer holds the GPU lock): engine::Engine::new(gpu, setup), then per frame
//! engine::Engine::submit(job, layers.inputs(..)) and engine::Engine::finish(pending) (or finish_with) in the order
//! submitted. A frame's input layers come through engine::Layers: engine::Files reads the files a job names.

pub mod engine;
pub mod fx;
pub mod gpu;
pub mod job;
pub mod pngio;
