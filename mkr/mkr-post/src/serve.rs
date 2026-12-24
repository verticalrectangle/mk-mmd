//! One output's frames finished in the order of their jobs: each job's inputs read ahead on reader threads, its frame
//! submitted while the frames before it are still on the GPU, its bytes taken back on a thread of their own.
//! `mkr-post serve` runs it over the jobs on its stdin, mk-film over the jobs of a render in the same process.

use std::sync::{Arc, mpsc};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use mk_base::fault::{caught, told};

use crate::engine::{self, Engine, Inputs, Layers, Picture};
use crate::fx::{Input, clip};
use crate::job::Job;

/// Jobs read ahead of the one on the GPU (their files decoded and uploaded meanwhile): enough for the reader threads
/// (mk post's eight) to stay busy while one job waits on a clip's decoder.
const AHEAD: usize = 12;
/// Jobs read further ahead still, only to name the clip frames they will ask (fx::clip::want): a clip's ffmpeg is
/// started where they will need it, seeking and decoding while the frames before are drawn (a start at a 4K clip's
/// frame takes up to seconds). mk post keeps more jobs than this in flight (postframes.SINK_LOOKAHEAD).
const LOOK: usize = 240;

/// A frame on its way out, in the jobs' order: drawn on the GPU (its bytes still to be taken back), or finished by
/// Python and handed on as it is.
enum Out {
    Drawn(engine::Pending),
    Finished { k: u32, darkest: f32, rgb: Vec<u8> },
}

/// Where the seconds of `frames` went, each on its own thread.
#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct Waits {
    /// The submitting thread waiting for the next job's inputs (its pictures still to be drawn, its files read).
    pub inputs: f64,
    /// It recording and submitting frames.
    pub submit: f64,
    /// It waiting for a readback buffer to come free (the GPU, or who takes the bytes, is behind).
    pub room: f64,
    /// The writing thread waiting for the GPU to finish a frame.
    pub gpu: f64,
    /// It in `put`.
    pub put: f64,
}

/// Every frame of `jobs` finished by `engine` from the inputs `layers` gives, `put` with its clip index, its darkest
/// luma and the encoder's bytes, in the jobs' order. The inputs are read on `readers` (the process's own threads when
/// there are none), a job's once `layers` has them (Layers::wait).
pub fn frames(engine: &Engine, jobs: impl Iterator<Item = Result<Job>> + Send + 'static, layers: Arc<dyn Layers>,
              readers: Option<Arc<rayon::ThreadPool>>, mut put: impl FnMut(u32, f32, &[u8]) -> Result<()> + Send)
              -> Result<Waits> {
    let (w, h) = engine.size();
    let (tx, rx) = mpsc::sync_channel::<mpsc::Receiver<Result<(Job, Inputs)>>>(AHEAD);
    let (look_tx, look_rx) = mpsc::sync_channel::<Result<Job>>(LOOK);
    let device = engine.gpu.device.clone();
    std::thread::spawn(move || {
        // each job as it comes, the clip frames it will ask wanted now (LOOK jobs before its files are read)
        let jobs = jobs.inspect(|job| {
            clip::turn();
            for op in job.iter().flat_map(|job| &job.ops) {
                for input in op.effect().inputs() {
                    match &input {
                        Input::Clip { source, index } => clip::want(source, *index),
                        Input::Made { by, .. } => by.0.want(),
                        _ => {}
                    }
                }
            }
        });
        for job in told("the jobs", jobs) {
            if look_tx.send(job).is_err() {
                break;
            }
        }
    });
    std::thread::spawn(move || {
        // each job's files read on a reader thread, AHEAD jobs ahead of the one on the GPU
        for job in look_rx {
            let (otx, orx) = mpsc::channel();
            if tx.send(orx).is_err() {
                break;
            }
            let (device, layers) = (device.clone(), layers.clone());
            let job = job.and_then(|job| caught("a job's pictures", || layers.wait(&job)).map(|()| job));
            let read = move || {
                let got = job.and_then(|job| caught("a job's reader", || layers.inputs(&job, w, h, &device)).map(|i| (job, i)));
                otx.send(got).ok();
            };
            match &readers {
                Some(pool) => pool.spawn_fifo(read),
                None => rayon::spawn(read),
            }
        }
    });
    let profile = std::env::var_os("MKR_POST_PROFILE").is_some();
    let secs = |a: Instant, b: Instant| (b - a).as_secs_f64();
    std::thread::scope(|s| {
        // each frame's bytes taken back and handed on by a thread of their own, in the order the frames were
        // submitted, while the GPU goes on with the frames after it (Engine::SLOTS in flight at most)
        let (ptx, prx) = mpsc::sync_channel::<Out>(engine::SLOTS - 2);
        let writer = s.spawn(move || -> Result<Waits> {
            let mut waits = Waits::default();
            for o in prx {
                let t0 = Instant::now();
                match o {
                    Out::Drawn(p) => engine.finish_with(p, |k, darkest, rgb| {
                        let t1 = Instant::now();
                        waits.gpu += secs(t0, t1);
                        put(k, darkest, rgb)?;
                        waits.put += t1.elapsed().as_secs_f64();
                        Ok(())
                    })?,
                    Out::Finished { k, darkest, rgb } => {
                        put(k, darkest, &rgb)?;
                        waits.put += t0.elapsed().as_secs_f64();
                    }
                }
            }
            Ok(waits)
        });
        let mut waits = Waits::default();
        let run = (|| -> Result<()> {
            for orx in rx {
                let t0 = Instant::now();
                let (job, inputs) = orx.recv().context("a job's reader stopped")??;
                let t1 = Instant::now();
                let out = match inputs.picture {
                    Picture::Finished(rgb) => {
                        let darkest = job.finished.as_ref().map_or(f32::NAN, |f| f.darkest);
                        if engine.yuv() {                // made NV12 on the GPU, as the frames drawn there are
                            Out::Drawn(engine.submit_finished(job.k, darkest, &rgb)?)
                        } else {
                            Out::Finished { k: job.k, darkest, rgb }
                        }
                    }
                    picture => Out::Drawn(engine.submit(&job, Inputs { picture, ..inputs })?),
                };
                let t2 = Instant::now();
                if ptx.send(out).is_err() {
                    break;                  // the writer stopped: its error says why
                }
                let t3 = Instant::now();
                waits.inputs += secs(t0, t1);
                waits.submit += secs(t1, t2);
                waits.room += secs(t2, t3);
                if profile {
                    eprintln!("profile frame {} inputs {:.2} run {:.2} out {:.2}", job.k, secs(t0, t1) * 1e3,
                              secs(t1, t2) * 1e3, secs(t2, t3) * 1e3);
                }
            }
            Ok(())
        })();
        drop(ptx);
        let wrote = writer.join().map_err(|_| anyhow!("the frames' writer panicked"))??;
        run?;
        Ok(Waits { gpu: wrote.gpu, put: wrote.put, ..waits })
    })
}
