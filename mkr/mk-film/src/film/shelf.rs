//! The pictures between the renderer and mk post's passes, kept on the GPU: every frame and layer mkr draws (output::Take)
//! under the path its file would have, until the last job that reads it has (engine::Layers). A picture is let go of once
//! every job that can read it is known and done; past a bound the renderer waits for the jobs, and where a job may still
//! ask for more than the bound holds, the oldest go to disk under their own paths and are read back from there.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use mk_base::fault::caught;
use mkr::output::{Handed, Take, write_image};
use mkr_post::engine::{self, Inputs, Layers};
use mkr_post::fx::{Cover, Decoded, Input};
use mkr_post::job::Job;
use mkr_post::pngio::Kind;

/// A held picture: what the renderer handed over, and a figure's Cover once a job asked for it.
#[derive(Clone)]
struct Held {
    picture: Handed,
    cover: Arc<Mutex<Option<Arc<Cover>>>>,
}

#[derive(Default)]
struct State {
    held: HashMap<PathBuf, Held>,
    bytes: u64,
    /// The files this render draws (None: it has not said yet).
    coming: Option<HashSet<PathBuf>>,
    /// Those of them on disk instead, written here (the bound).
    spilled: HashSet<PathBuf>,
    /// Those let go of: a job that asks for one was not foreseen (`reach` too short).
    gone: HashSet<PathBuf>,
    /// Jobs still to read a picture.
    uses: HashMap<PathBuf, u32>,
    /// Jobs known and not yet read, by clip index: whether each waits for a picture still to be drawn.
    turns: BTreeMap<u32, bool>,
    /// The clip index of the last job known.
    known: i64,
    /// No job comes after those known.
    ended: bool,
    /// The renderer has drawn everything.
    drawn: bool,
    /// Files on their way to the disk.
    writing: usize,
    failed: Option<String>,
    most: u64,
    waited: f64,
    spills: usize,
}

pub struct Shelf {
    state: Mutex<State>,
    turn: Condvar,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Bytes held before the renderer waits.
    room: u64,
    /// The Blender frame of clip index 0.
    frame0: i64,
    /// How many frames after its own a picture may still be asked for (None: any).
    reach: Option<i64>,
    /// The frames asked for longer than `reach`, each with the last frame that does.
    until: HashMap<i64, i64>,
    /// Pictures written as files too once they are drawn (the jobs' planner reads them), and who writes them.
    files: HashSet<PathBuf>,
    writers: rayon::ThreadPool,
}

/// Threads writing `files`.
const WRITERS: usize = 4;
/// How long the renderer waits for a planner that has named no job before it takes it to be waiting for a picture.
const PATIENCE: Duration = Duration::from_millis(100);

/// What `Shelf::report` says of a run.
#[derive(serde::Serialize)]
pub struct Report {
    /// The most held at once, MB.
    pub most_mb: u64,
    /// Seconds the renderer waited for the jobs to catch up.
    pub render_waited: f64,
    /// Pictures that went by way of the disk.
    pub spilled: usize,
}

/// The files a job names that a renderer may have drawn.
pub fn paths(job: &Job) -> Vec<PathBuf> {
    let named = [&job.png, &job.layer, &job.negative, &job.keep].into_iter().flatten().map(PathBuf::from);
    let mut all: Vec<PathBuf> = named.collect();
    for op in &job.ops {
        for input in op.effect().inputs() {
            if let Input::Png(p, _) = input {
                all.push(p.into());
            }
        }
    }
    all.sort();
    all.dedup();
    all
}

/// The Blender frame a picture's file is named after.
pub fn frame_of(path: &Path) -> Option<i64> {
    path.file_stem()?.to_str()?.parse().ok()
}

fn size_of(p: &Handed) -> u64 {
    p.words.size() + p.grey.as_ref().map_or(0, |g| g.0.size())
}

impl Shelf {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, room: u64, frame0: i64, reach: Option<i64>, until: HashMap<i64, i64>,
               files: HashSet<PathBuf>)
               -> Result<Shelf> {
        let writers = rayon::ThreadPoolBuilder::new().num_threads(WRITERS).thread_name(|i| format!("film-write-{i}")).build()?;
        Ok(Shelf { state: Mutex::new(State { known: -1, ..State::default() }), turn: Condvar::new(), device, queue, room,
                   frame0, reach, until, files, writers })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A job comes (in the jobs' order, before `inputs` is asked for it).
    pub fn expect(&self, job: &Job) {
        let mut s = self.lock();
        for p in paths(job) {
            *s.uses.entry(p).or_default() += 1;
        }
        s.turns.insert(job.k, false);
        s.known = s.known.max(job.k as i64);
        self.turn.notify_all();
    }

    /// No more jobs come.
    pub fn end(&self) {
        let mut s = self.lock();
        s.ended = true;
        self.sweep(&mut s);
        self.turn.notify_all();
    }

    /// Every file handed over so far is on the disk (or its writing failed).
    pub fn settled(&self) {
        let s = self.lock();
        drop(self.turn.wait_while(s, |s| s.writing > 0).unwrap_or_else(|e| e.into_inner()));
    }

    /// The renderer has drawn everything, or stopped (`error`).
    pub fn drawn(&self, error: Option<String>) {
        let mut s = self.lock();
        s.drawn = true;
        if s.failed.is_none() {
            s.failed = error;
        }
        self.turn.notify_all();
    }

    /// Stop whoever waits here: the run failed elsewhere.
    pub fn fail(&self, why: &str) {
        self.lock().failed.get_or_insert_with(|| why.to_string());
        self.turn.notify_all();
    }

    pub fn report(&self) -> Report {
        let s = self.lock();
        Report { most_mb: s.most >> 20, render_waited: (s.waited * 100.0).round() / 100.0, spilled: s.spills }
    }

    /// The files written here: the run's own, removed when it ends.
    pub fn written(&self) -> Vec<PathBuf> {
        let s = self.lock();
        let drawn = |p: &&PathBuf| s.coming.as_ref().is_some_and(|c| c.contains(*p));
        s.spilled.iter().chain(self.files.iter().filter(drawn)).cloned().collect()
    }

    /// Let go of every picture no job can read any more.
    fn sweep(&self, s: &mut State) {
        let State { held, uses, bytes, gone, .. } = s;
        let (known, ended, reach) = (s.known + self.frame0, s.ended, self.reach);
        held.retain(|p, h| {
            let read = uses.get(p).copied().unwrap_or(0) == 0
                && (ended || matches!((frame_of(p), reach), (Some(f), Some(r)) if known >= (f + r).max(self.until.get(&f).copied().unwrap_or(f))));
            if read {
                *bytes -= size_of(&h.picture);
                gone.insert(p.clone());
            }
            !read
        });
    }

    fn insert(&self, s: &mut State, path: PathBuf, held: Held) {
        s.bytes += size_of(&held.picture);
        s.most = s.most.max(s.bytes);
        if let Some(old) = s.held.insert(path, held) {
            s.bytes -= size_of(&old.picture);
        }
        self.turn.notify_all();
    }

    /// `buf`'s bytes on the CPU.
    fn read_back(&self, buf: &wgpu::Buffer) -> Result<Vec<u8>> {
        let read = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shelf read back"), size: buf.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shelf read back") });
        enc.copy_buffer_to_buffer(buf, 0, &read, 0, buf.size());
        let at = self.queue.submit([enc.finish()]);
        self.mapped(&read, Some(at), |bytes| bytes.to_vec())
    }

    /// `take` of `buf`'s bytes (MAP_READ) once submission `at` is done.
    fn mapped<R>(&self, buf: &wgpu::Buffer, at: Option<wgpu::SubmissionIndex>, take: impl FnOnce(&[u8]) -> R) -> Result<R> {
        let (tx, rx) = mpsc::channel();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        self.device.poll(wgpu::PollType::Wait { submission_index: at, timeout: None }).context("GPU wait")?;
        rx.recv().context("GPU read back")?.context("GPU read back")?;
        let got = take(&buf.slice(..).get_mapped_range().context("GPU read back")?);
        buf.unmap();
        Ok(got)
    }

    fn write(&self, path: &Path, p: &Handed) -> Result<()> {
        write_image(path, p.size.0, p.size.1, 4, &self.read_back(&p.words)?)
    }

    /// The oldest frame's pictures to disk, for a job still unknown (called with more held than the bound and nothing
    /// to let go of).
    fn spill(&self) -> Result<()> {
        let (path, held) = {
            let s = self.lock();
            let Some(oldest) = s.held.keys().filter(|p| s.uses.get(*p).copied().unwrap_or(0) == 0)
                .min_by_key(|p| frame_of(p)).cloned() else { return Ok(()) };
            let held = s.held[&oldest].clone();
            (oldest, held)
        };
        self.write(&path, &held.picture)?;
        let mut s = self.lock();
        if let Some(h) = s.held.remove(&path) {
            s.bytes -= size_of(&h.picture);
        }
        s.spilled.insert(path);
        s.spills += 1;
        Ok(())
    }

    /// Wait until every picture of `job` this render draws is held (or on disk).
    fn wait_for(&self, job: &Job) -> Result<()> {
        let all = paths(job);
        let mut s = self.lock();
        for p in &all {
            loop {
                if let Some(why) = &s.failed {
                    bail!("{why}");
                }
                if s.held.contains_key(p) || s.spilled.contains(p) || s.coming.as_ref().is_some_and(|c| !c.contains(p)) {
                    break;
                }
                if s.gone.contains(p) {
                    bail!("{}: let go of before frame {} asked for it", p.display(), job.k as i64 + self.frame0);
                }
                if s.drawn {
                    bail!("{}: the render ended without it", p.display());
                }
                if s.turns.insert(job.k, true) != Some(true) {
                    self.turn.notify_all();             // the renderer may be waiting for this very job
                }
                s = self.turn.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        }
        s.turns.insert(job.k, false);
        Ok(())
    }

    fn cover(&self, held: &Held, w: u32, h: u32) -> Result<Arc<Cover>> {
        let mut cover = held.cover.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(c) = &*cover {
            return Ok(c.clone());
        }
        let made = match &held.picture.grey {
            Some((buf, pitch)) => self.mapped(buf, held.picture.at.clone(), |px| Cover::new(px, *pitch, w, h))?,
            None => {                                   // a picture in colours read as a figure: its luma
                let luma: Vec<u8> = self.read_back(&held.picture.words)?.as_chunks::<4>().0.iter()
                    .map(|p| mkr_post::pngio::luma(p[0], p[1], p[2]) as u8).collect();
                Cover::new(&luma, w as usize, w, h)
            }
        };
        Ok(cover.insert(Arc::new(made)).clone())
    }
}

impl Shelf {
    /// Writes a picture the jobs' planner reads itself as a file too.
    fn filed(self: &Arc<Self>, path: &Path, picture: &Handed) {
        if self.files.contains(path) {
            let (shelf, path, picture) = (self.clone(), path.to_owned(), picture.clone());
            self.lock().writing += 1;
            self.writers.spawn_fifo(move || {
                if let Err(e) = caught("a picture's writer", || shelf.write(&path, &picture)) {
                    shelf.fail(&format!("{e:#}"));
                }
                shelf.lock().writing -= 1;
                shelf.turn.notify_all();
            });
        }
    }
}

impl Take for Shelf {
    fn coming(&self, paths: Vec<PathBuf>) {
        self.lock().coming = Some(paths.into_iter().collect());
        self.turn.notify_all();
    }

    fn put(self: Arc<Self>, path: PathBuf, picture: Handed) {
        self.filed(&path, &picture);
        let mut s = self.lock();
        self.insert(&mut s, path, Held { picture, cover: Default::default() });
    }

    fn again(self: Arc<Self>, from: &Path, to: &Path) -> bool {
        let Some(held) = self.lock().held.get(from).cloned() else { return false };
        self.filed(to, &held.picture);
        let mut s = self.lock();
        self.insert(&mut s, to.to_path_buf(), held);
        true
    }

    fn room(&self, _k: usize) -> Result<()> {
        let t0 = Instant::now();
        let mut idled = false;
        let mut s = self.lock();
        loop {
            if let Some(why) = &s.failed {
                bail!("{why}");
            }
            self.sweep(&mut s);
            // the first job not yet read waits for a picture to come: nothing here comes free before it does
            let idle = s.turns.is_empty() && !s.ended;
            let stuck = s.turns.first_key_value().map_or(s.ended || idled, |(_, waits)| *waits);
            if s.bytes < self.room {
                break;
            }
            if stuck {
                let before = s.bytes;
                drop(s);
                self.spill()?;
                s = self.lock();
                if s.bytes >= before {
                    break;                              // every one held is asked for: they stay, the renderer goes on
                }
                continue;
            }
            // no job is known and more are to come: their planner may be waiting for a picture (`files`) itself
            let (got, out) = self.turn.wait_timeout(s, PATIENCE).unwrap_or_else(|e| e.into_inner());
            s = got;
            idled = idle && out.timed_out();
        }
        s.waited += t0.elapsed().as_secs_f64();
        Ok(())
    }
}

impl Layers for Shelf {
    fn wait(&self, job: &Job) -> Result<()> {
        self.wait_for(job)
    }

    fn inputs(&self, job: &Job, w: u32, h: u32, device: &wgpu::Device) -> Result<Inputs> {
        let got = engine::read(job, w, h, device, self)?;
        let mut s = self.lock();
        for p in paths(job) {
            if let Some(n) = s.uses.get_mut(&p) {
                *n = n.saturating_sub(1);
            }
        }
        s.turns.remove(&job.k);
        self.sweep(&mut s);
        self.turn.notify_all();
        Ok(got)
    }

    fn held(&self, path: &str, kind: Kind, w: u32, h: u32) -> Result<Option<Decoded>> {
        let Some(held) = self.lock().held.get(Path::new(path)).cloned() else { return Ok(None) };
        let size = held.picture.size;
        if kind == Kind::Own {
            let words = self.read_back(&held.picture.words)?;
            return Ok(Some(Decoded::Sized(bytemuck::pod_collect_to_vec(&words), [size.0, size.1])));
        }
        if size != (w, h) {
            return Err(anyhow!("{path}: drawn {}x{}, not {w}x{h}", size.0, size.1));
        }
        let cover = if kind == Kind::Luma { Some(self.cover(&held, w, h)?) } else { None };
        Ok(Some(Decoded::Held(held.picture.words, cover)))
    }
}
