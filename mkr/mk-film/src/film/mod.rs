//! Render, post and encode in one process (docs/design.md: Rendering and post, In one process): mkr draws an output's
//! frames and layers, mk post's passes finish each frame from them on the same device, and the encoder takes the
//! finished frames, with no picture file between.

mod encode;
mod shelf;
pub mod stays;

use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use mkr::output::Take;
use mkr_post::engine::Engine;
use mkr_post::job::{Job, Setup};
use serde::Deserialize;
use serde_json::{Value, json};

use encode::{Encoder, Shape};
use shelf::Shelf;

/// What to draw. Its `out` is the folder the pictures' paths are in: point files are written there, and pictures only on
/// the way (Shelf). (`threads` is not read: the encoder of draws here is one thread.)
pub type RenderJob = mkr::run::Draw;

/// A render's job file (`run`): `mkr render`'s flags; `params` and `layers` the objects its files hold.
#[derive(Deserialize)]
struct RenderFile {
    bake: PathBuf,
    output: String,
    #[serde(default)]
    frames: Option<String>,
    out: PathBuf,
    samples: u32,
    percent: u32,
    #[serde(default)]
    shutter: Option<f32>,
    #[serde(default)]
    params: Option<Value>,
    #[serde(default)]
    layers: Option<Value>,
}

impl RenderFile {
    fn job(self) -> Result<RenderJob> {
        Ok(RenderJob {
            bake: mkr::bake::Bake::open(&self.bake)?, output: self.output, frames: self.frames, out: self.out,
            samples: self.samples, percent: self.percent, shutter: self.shutter,
            params: self.params.as_ref().map(mkr::params::Params::parse).transpose()?.unwrap_or_default(), threads: None,
            layers: self.layers.as_ref().map(mkr::layers::Request::parse).transpose()?,
        })
    }
}

/// How to finish and encode it.
#[derive(Deserialize)]
pub struct PostJob {
    /// The output's setup (its `yuv` is not read: the one here is).
    pub setup: Setup,
    /// The Blender frame of clip index 0.
    pub frame0: i64,
    /// The clip index of the first frame to encode: those before it are drawn and finished for what they leave to it.
    #[serde(default)]
    pub first: u32,
    /// How many frames after its own a job may read a picture (none: any number).
    #[serde(default)]
    pub reach: Option<i64>,
    /// With `reach`: the frames whose pictures are asked for by later frames than it says, and the last that does.
    #[serde(default)]
    pub until: HashMap<i64, i64>,
    /// ffmpeg's arguments, `{out}` for the video; none: OUT is "-" and gets the frames as mkr-post serve's records.
    #[serde(default)]
    pub encoder: Option<Vec<String>>,
    /// The frames as NV12 for the encoder, its right and bottom edges repeated `pad` pixels on; else rgb24.
    #[serde(default)]
    pub yuv: bool,
    #[serde(default)]
    pub pad: [usize; 2],
    /// The pictures the jobs' planner reads itself: written as files too as soon as they are drawn, removed at the end.
    #[serde(default)]
    pub files: Vec<PathBuf>,
    /// The pictures to draw, where the others are in the render's folder already; none: all of them.
    #[serde(default)]
    pub draw: Option<HashSet<PathBuf>>,
    /// Keep what of the video there would come out the same (stays.rs); none: all of it is made anew.
    #[serde(default)]
    pub keep: Option<stays::Keep>,
}

/// The frames' jobs, in the clip's order, as they are planned.
pub struct Feed {
    /// The last one is the clip's last frame; an error stops the run. Read ahead of the frames on a thread of its own,
    /// which `make` leaves behind when it fails: a planner beside it sends them over a channel, whose end is then gone.
    pub jobs: Box<dyn Iterator<Item = Result<Job>> + Send>,
    /// Called once the render's point files are on disk, before a frame is drawn: what the jobs are planned from.
    pub points: Box<dyn Fn() + Send + Sync>,
}

impl Feed {
    pub fn of(jobs: impl Iterator<Item = Result<Job>> + Send + 'static) -> Feed {
        Feed { jobs: Box::new(jobs), points: Box::new(|| ()) }
    }

    /// The jobs in lines of JSON; with `open` they must end with `{"end": true}` (a planner that stops half way does not
    /// say it).
    fn lines(lines: impl Iterator<Item = std::io::Result<String>> + Send + 'static, open: bool) -> Feed {
        let mut lines = lines.filter(|l| l.as_ref().map_or(true, |l| !l.trim().is_empty()));
        Feed::of(std::iter::from_fn(move || {
            let Some(line) = lines.next() else {
                return open.then(|| Err(anyhow!("the frames' planner stopped before the last frame")));
            };
            let job = line.context("reading the jobs").and_then(|l| {
                let v: Value = serde_json::from_str(&l).with_context(|| format!("not a job: {l}"))?;
                if v.get("end").is_some() {
                    return Ok(None);
                }
                Job::deserialize(&v).map(Some).with_context(|| format!("not a job: {l}"))
            });
            job.transpose()
        }))
    }
}

/// Bytes of pictures on the GPU before the renderer waits for the passes.
const ROOM: u64 = 2 << 30;
/// Threads reading what the jobs name (files, a clip's frames).
const READERS: usize = 8;

fn load<T: for<'a> Deserialize<'a>>(path: &Path) -> Result<T> {
    let text = std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    serde_json::from_slice(&text).with_context(|| format!("{}", path.display()))
}

/// The jobs as they come, each made known to the shelf at once however far the frames are: what a picture still has to
/// wait for is known the sooner.
struct Jobs {
    jobs: Box<dyn Iterator<Item = Result<Job>> + Send>,
    shelf: Arc<Shelf>,
    done: bool,
    /// The jobs, for what is written down of the video (stays.rs).
    noted: Option<Arc<Mutex<stays::Notes>>>,
}

impl Iterator for Jobs {
    type Item = Result<Job>;

    fn next(&mut self) -> Option<Result<Job>> {
        if self.done {
            return None;
        }
        let got = self.jobs.next();
        self.done = !matches!(got, Some(Ok(_)));
        match &got {
            Some(Ok(job)) => {
                if let Some(noted) = &self.noted {
                    noted.lock().unwrap_or_else(|e| e.into_inner()).add(job);
                }
                self.shelf.expect(job);
            }
            Some(Err(e)) => self.shelf.fail(&format!("{e:#}")),
            None => self.shelf.end(),
        }
        got
    }
}

/// Where the finished frames go.
enum Sink {
    /// The video, written as one.
    Encoder(Encoder),
    /// Each frame's clip index, darkest luma and bytes, as mkr-post serve writes them.
    Records(std::io::Stdout),
    /// The parts of it made anew, each a video of its own, without sound (`parts`' paths), one after the other.
    Parts { left: std::vec::IntoIter<(Range<usize>, PathBuf)>, now: Option<(Range<usize>, Encoder)>, argv: Vec<String>, shape: Option<Shape> },
}

/// Where a finished file (a video, a still) is written until it is whole: the one there stays until then.
pub fn beside(file: &Path) -> PathBuf {
    file.with_extension(format!("next.{}", file.extension().unwrap_or_default().to_string_lossy()))
}

/// ffmpeg's arguments with `{out}` for `out`.
fn filled(argv: &[String], out: &str) -> Vec<String> {
    argv.iter().map(|a| if a == "{out}" { out.to_string() } else { a.clone() }).collect()
}

impl Sink {
    fn put(&mut self, k: u32, darkest: f32, bytes: &[u8]) -> Result<()> {
        match self {
            Sink::Encoder(e) => e.put(bytes),
            Sink::Records(o) => {
                let mut o = o.lock();
                o.write_all(&k.to_le_bytes())?;
                o.write_all(&darkest.to_le_bytes())?;
                Ok(o.write_all(bytes)?)
            }
            Sink::Parts { left, now, argv, shape } => {
                let k = k as usize;
                if now.as_ref().is_some_and(|(r, _)| k >= r.end) {
                    now.take().map_or(Ok(()), |(_, e)| e.finish())?;
                }
                if now.is_none() {
                    *now = left.next().map(|(r, path)| Ok::<_, anyhow::Error>((r, Encoder::start(&filled(argv, &path.to_string_lossy()), *shape)?)))
                        .transpose()?;
                }
                match now {
                    Some((r, e)) if r.contains(&k) => e.put(bytes),
                    _ => Ok(()),                        // finished for what the frames after it carry on
                }
            }
        }
    }

    fn finish(self) -> Result<()> {
        match self {
            Sink::Encoder(e) | Sink::Parts { now: Some((_, e)), .. } => e.finish(),
            Sink::Records(_) | Sink::Parts { now: None, .. } => Ok(()),
        }
    }
}

/// The video put together: the groups of `was` that stay and the `parts` made anew, in the clip's order, with the sound.
fn join(argv: &[String], was: &Path, parts: &[(Range<usize>, PathBuf)], frames: usize, out: &Path) -> Result<()> {
    let there = stays::Stream::open(was)?;
    if there.count() != frames {
        bail!("{}: {} frames, not {frames}", was.display(), there.count());
    }
    let anew = parts.iter().map(|(_, p)| stays::Stream::open(p)).collect::<Result<Vec<_>>>()?;
    let mut from: Vec<_> = (0..frames).map(|k| (&there, k)).collect();
    for ((r, path), s) in parts.iter().zip(&anew) {
        if s.count() != r.len() {
            bail!("{}: {} frames, not {}", path.display(), s.count(), r.len());
        }
        from[r.clone()].iter_mut().enumerate().for_each(|(i, f)| *f = (s, i));
    }
    let argv = filled(argv, &out.to_string_lossy());
    let (program, args) = argv.split_first().context("the post job's join is empty")?;
    let mut ffmpeg = std::process::Command::new(program).args(args).stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::null()).spawn().with_context(|| format!("cannot start {program}"))?;
    let wrote = (|| -> Result<()> {
        let mut pipe = std::io::BufWriter::with_capacity(1 << 20, ffmpeg.stdin.take().context("ffmpeg's stdin")?);
        there.write(&from, &mut pipe)?;
        Ok(pipe.flush()?)
    })();
    let status = ffmpeg.wait().context("waiting for ffmpeg")?;
    if !status.success() {
        bail!("ffmpeg failed ({status}) joining {}", out.display());
    }
    wrote
}

/// What a run makes anew of a video some of which stays (`keep`), known once every job is.
struct Known {
    plan: stays::Plan,
    /// The jobs to finish.
    jobs: Vec<Job>,
    pictures: HashSet<PathBuf>,
}

/// What every frame of a video depends on besides its own job: the output's setup and tables, how it is encoded, and
/// this program.
fn base(post: &PostJob) -> Result<Vec<u8>> {
    let mut h = blake3::Hasher::new();
    let mut setup = post.setup.clone();                 // its tables' paths are this run's: they are known by their bytes
    let looks = setup.spans.iter_mut().map(|l| (&mut l.vignette, &mut l.grain.file));
    for f in [(&mut setup.vignette, &mut setup.grain.file)].into_iter().chain(looks).flat_map(|(v, g)| [v, g]) {
        h.update(blake3::hash(&std::fs::read(&*f).with_context(|| format!("cannot read {f}"))?).as_bytes());
        f.clear();
    }
    h.update(format!("{setup:?} {:?} {:?} {:?}", post.keep.as_ref().map(|k| &k.segment), post.yuv, post.pad).as_bytes());
    let me = std::env::current_exe().and_then(std::fs::metadata)?;
    h.update(format!("{} {:?}", me.len(), me.modified()?).as_bytes());
    Ok(h.finalize().as_bytes().to_vec())
}

/// `make` from two job files. The post job's `setup` names a JSON file there, and its `jobs` the file of the frames'
/// jobs, a JSON line each in the clip's order; "-": on stdin, while the render goes on (then `{"end": true}` closes
/// them).
pub fn run(render: &Path, post: &Path, out: &str) -> Result<Value> {
    let (render, mut post): (RenderFile, Value) = (load(render)?, load(post)?);
    post["setup"] = load(Path::new(post["setup"].as_str().context("the post job names no setup")?))?;
    let jobs = post["jobs"].as_str().context("the post job names no jobs")?;
    let feed = if jobs == "-" {
        let points = Box::new(|| println!("{}", json!({"points": true})));
        Feed { points, ..Feed::lines(BufReader::new(std::io::stdin()).lines(), true) }
    } else {
        let f = std::fs::File::open(jobs).with_context(|| format!("cannot read {jobs}"))?;
        Feed::lines(BufReader::new(f).lines(), false)
    };
    make(Some(render.job()?), PostJob::deserialize(&post).context("the post job")?, feed, out, &AtomicBool::new(false))
}

/// Draw `render` (none: the frames and layers the jobs name are on disk), finish it as `post` and the jobs of `feed` say,
/// and encode it into `out`; the run's report. `over`: set once the render's last file is written.
pub fn make(render: Option<RenderJob>, post: PostJob, feed: Feed, out: &str, over: &AtomicBool) -> Result<Value> {
    let t0 = Instant::now();
    let Feed { jobs, points } = feed;
    let mut setup = post.setup.clone();
    setup.yuv = post.yuv;
    let [w, h] = setup.size.map(|v| v as usize);
    if post.encoder.is_none() && out != "-" {
        bail!("the post job names no encoder for {out}");
    }
    let (gpu, shared) = if render.is_some() {
        let gpu = mkr::gpu::Gpu::with(wgpu::Features::SHADER_F64)?;
        let shared = mkr_post::gpu::Gpu::from_device(gpu.device.clone(), gpu.queue.clone(), gpu.info.clone());
        (Some(gpu), shared)
    } else {
        (None, mkr_post::gpu::Gpu::new()?)
    };
    let shelf = Arc::new(Shelf::new(shared.device.clone(), shared.queue.clone(), ROOM, post.frame0, post.reach, post.until.clone(),
                                    post.files.iter().cloned().collect())?);
    // with something of the video there to keep, every job is known before a frame is drawn: what each is made from says
    // which stay
    let known: OnceLock<Result<Known, String>> = OnceLock::new();
    let (video, pictures) = (PathBuf::from(out), render.as_ref().map(|r| r.out.clone()));
    let keep = post.keep.as_ref().filter(|_| video.is_file());
    let learn = |jobs: Box<dyn Iterator<Item = Result<Job>> + Send>| -> Result<Known> {
        let keep = keep.context("nothing to keep")?;
        let mut notes = stays::Notes::new(keep);
        let mut jobs = jobs.inspect(|j| j.iter().for_each(|j| notes.add(j))).collect::<Result<Vec<Job>>>()?;
        let plan = stays::Plan::new(&notes, &base(&post)?, keep, pictures.as_deref(), &video);
        let mut finishes = plan.finish.iter();
        jobs.retain(|_| *finishes.next().unwrap_or(&false));
        let pictures = jobs.iter().flat_map(shelf::paths).collect();
        Ok(Known { plan, jobs, pictures })
    };
    let readers = Arc::new(rayon::ThreadPoolBuilder::new().num_threads(READERS)
        .thread_name(|i| format!("film-read-{i}")).build()?);
    let shape = (post.yuv && post.pad != [0, 0]).then_some(Shape { w, h, right: post.pad[0], bottom: post.pad[1] });
    // (frames, the darkest luma of them all, when the first came)
    let seen = Mutex::new((0usize, f32::INFINITY, None::<f64>));
    let noted = post.keep.as_ref().filter(|_| keep.is_none()).map(|k| Arc::new(Mutex::new(stays::Notes::new(k))));
    let mut parts: Vec<(Range<usize>, PathBuf)> = Vec::new();
    // it is written beside the one there, which stays until the new one is whole
    let next = beside(&video);
    let unfinished = next.to_string_lossy().into_owned();
    let mut begun = false;
    // the jobs come over a channel (None: that was the last), so that a render that fails stops the wait for the next one
    let (tx, rx) = std::sync::mpsc::channel::<Option<Result<Job>>>();
    let failed = tx.clone();
    std::thread::spawn(move || jobs.map(Some).chain([None]).map(|j| tx.send(j).is_ok()).take_while(|sent| *sent).for_each(drop));
    let mut jobs = Some(Box::new(std::iter::from_fn(move || rx.recv().ok().flatten())) as Box<dyn Iterator<Item = Result<Job>> + Send>);
    let only = || match (keep, &post.draw) {
        (None, draw) => Ok(draw.clone().unwrap_or_default()),
        (Some(_), draw) => {
            let k = known.wait().as_ref().map_err(|e| anyhow!("{e}"))?;
            Ok(k.pictures.iter().filter(|p| draw.as_ref().is_none_or(|d| d.contains(*p))).cloned().collect())
        }
    };
    let (drawn, finished) = std::thread::scope(|s| {
        let drawing = s.spawn(|| {
            let render = render.filter(|r| r.frames.is_some() || r.layers.is_some());
            let (Some(render), Some(gpu)) = (render, gpu) else {        // the pictures are all files
                shelf.coming(Vec::new());
                points();
                shelf.drawn(None);
                return Ok(Value::Null);
            };
            let take: Arc<dyn Take> = shelf.clone();
            let only: Option<&dyn Fn() -> Result<HashSet<PathBuf>>> = (keep.is_some() || post.draw.is_some()).then_some(&only);
            let host = mkr::run::Host { gpu: Some(gpu), take: Some(take), points: Some(&*points), only };
            let draw = || mkr::run::draw(RenderJob { threads: Some(1), ..render }, host);
            let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(draw))
                .unwrap_or_else(|_| Err(anyhow!("the renderer panicked")));
            let error = got.as_ref().err().map(|e| format!("mkr: {e:#}"));
            if let Some(e) = &error {
                failed.send(Some(Err(anyhow!("{e}")))).ok();
            }
            shelf.drawn(error);
            shelf.settled();
            over.store(true, Ordering::Release);
            got
        });
        let finished = (|| {
            let engine = Engine::new(shared, setup)?;
            let ready = t0.elapsed().as_secs_f64();
            let jobs = jobs.take().context("the jobs")?;
            let jobs: Box<dyn Iterator<Item = Result<Job>> + Send> = if keep.is_some() {
                let k = known.get_or_init(|| learn(jobs).map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))?;
                k.jobs.iter().for_each(|j| shelf.expect(j));
                shelf.end();
                Box::new(k.jobs.clone().into_iter().map(Ok))
            } else {
                let (tx, rx) = std::sync::mpsc::channel();
                let jobs = Jobs { jobs, shelf: shelf.clone(), done: false, noted: noted.clone() };
                std::thread::spawn(move || jobs.map(|j| tx.send(j).is_ok()).take_while(|sent| *sent).for_each(drop));
                Box::new(rx.into_iter())
            };
            let mut sink = match (&post.encoder, known.get().and_then(|k| k.as_ref().ok()), keep) {
                (None, ..) => Sink::Records(std::io::stdout()),
                (Some(_), Some(k), Some(keep)) if !k.plan.whole() => {
                    parts = k.plan.fresh.iter().enumerate()
                        .map(|(i, r)| (r.clone(), video.with_extension(format!("part{i}.mp4")))).collect();
                    Sink::Parts { left: parts.clone().into_iter(), now: None, argv: keep.segment.clone(), shape }
                }
                (Some(argv), ..) => {
                    begun = out != "-";
                    Sink::Encoder(Encoder::start(&filled(argv, if begun { &unfinished } else { out }), shape)?)
                }
            };
            let waits = mkr_post::serve::frames(&engine, jobs, shelf.clone(), Some(readers), |k, darkest, bytes| {
                if k < post.first {
                    return Ok(());
                }
                {
                    let mut s = seen.lock().unwrap_or_else(|e| e.into_inner());
                    *s = (s.0 + 1, s.1.min(darkest), s.2.or(Some(t0.elapsed().as_secs_f64())));
                }
                sink.put(k, darkest, bytes)
            })?;
            Ok::<_, anyhow::Error>((ready, waits, sink))
        })();
        if let Err(e) = &finished {
            known.get_or_init(|| Err(format!("{e:#}")));     // the renderer may be waiting to hear what to draw
            shelf.fail(&format!("{e:#}"));
        }
        (drawing.join().unwrap_or_else(|_| Err(anyhow!("the renderer panicked"))), finished)
    });
    for p in shelf.written() {
        std::fs::remove_file(p).ok();
    }
    let finished = finished.and_then(|(ready, waits, sink)| Ok((ready, waits, drawn?, sink)));
    let made = t0.elapsed().as_secs_f64();
    let clean = || parts.iter().for_each(|(_, p)| {
        std::fs::remove_file(p).ok();
    });
    let whole = finished.and_then(|(ready, waits, drawn, sink)| {
        sink.finish().with_context(|| out.to_string())?;
        Ok((ready, waits, drawn))
    });
    let known = known.into_inner().and_then(|k| k.ok());
    let whole = whole.and_then(|done| {
        if let (Some(k), Some(keep), false) = (&known, keep, parts.is_empty()) {
            begun = true;
            join(&keep.join, &video, &parts, k.plan.frames(), &next)?;
        }
        if begun {
            std::fs::rename(&next, &video).with_context(|| format!("cannot write {out}"))?;
        }
        Ok(done)
    });
    clean();
    if begun && whole.is_err() {
        std::fs::remove_file(&next).ok();
    }
    let (ready, waits, drawn) = whole?;
    let anew = match (&noted, &post.keep) {
        (Some(noted), Some(keep)) => {
            let notes = noted.lock().unwrap_or_else(|e| e.into_inner());
            Some(stays::Plan::new(&notes, &base(&post)?, keep, pictures.as_deref(), &video))
        }
        _ => None,
    };
    let kept = known.as_ref().map_or(0, |k| k.plan.stay());
    let plan = known.as_ref().map(|k| &k.plan).or(anew.as_ref());
    if let (Some(plan), Some(keep)) = (plan, &post.keep) {
        plan.save(&keep.state, &video)?;
    }
    let (frames, darkest, first) = seen.into_inner().unwrap_or_else(|e| e.into_inner());
    let r = |v: f64| (v * 1000.0).round() / 1000.0;
    Ok(json!({
        "frames": known.as_ref().map_or(frames, |k| k.plan.frames()), "kept": kept, "not_kept": plan.and_then(|p| p.unknown.as_ref()),
        "size": [w, h], "min_luma": if frames > 0 { json!(darkest) } else { Value::Null },
        "seconds": r(t0.elapsed().as_secs_f64()), "ready_seconds": r(ready), "first_frame_seconds": first.map(r),
        "last_frame_seconds": r(made), "waits": waits, "shelf": shelf.report(), "render": drawn,
    }))
}
