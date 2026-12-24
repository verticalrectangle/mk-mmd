//! Clips mkr-post decodes itself, as footage's true read decodes them (Clip.frame(i, true=True)): ffmpeg hands
//! over each frame's own planes (`-f rawvideo` in the clip's own pixel format, nothing converted) and the GPU turns them
//! into RGB by the clip's own matrix and range (`Source::luts`; shaders/fx_sky.wgsl `yuv`: footage.yuv_rgb).
//!
//! Frame i of a clip is the frame on screen i / fps into it by the frames' own timestamps (`Table`: the clip's packets'
//! timestamps, asked of ffprobe once; footage's true read picks the same), whatever was read before: a run of
//! ffmpeg that starts at a frame keeps the clip's timestamps (`-copyts`), seeks a few frames before it and drops what
//! comes before it by its timestamp (`select`), so its first frame is that one and every frame after it the next by
//! timestamp. (ffmpeg's own cut after a seek is a frame early now and then: counting on from it put a frame of a clip
//! one frame late for as long as that run read on.)
//!
//! A run decodes AHEAD frames past the furthest asked of it on a thread of its own, on the card's decoder
//! (`-hwaccel vaapi`) where sky asks for it (an H.264 clip: the card gives the very planes the software
//! decoder does). Runs are started before they are needed (`want`: mkr-post's jobs read far ahead of the ones on the
//! GPU name the frames they will ask), read on in order, and a new one started only on a jump back or more than SKIP
//! frames ahead, as the true read does; RUNS a clip at once (a looping sky: the one at its end and the one at its
//! start), the one asked longest ago let go of first.

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

use anyhow::{Context, Result, anyhow, bail};
use mk_base::fault::caught;
use serde::Deserialize;

/// Frames read on rather than starting ffmpeg again at the frame (footage.SKIP: a start decodes on from the key
/// frame before).
pub const SKIP: u32 = 120;
/// Frames a run keeps behind the furthest asked of it (the jobs read ahead of the one on the GPU, not always in order,
/// ask frames a few apart: main.rs AHEAD; a clip at the video's own rate, one a frame).
const KEPT: u32 = 12;
/// Frames a run decodes past the furthest asked of it (or past where it starts), before they are asked.
const AHEAD: u32 = 3;
/// Runs of a clip at once: the one read now, one started ahead of need (`want`), one for a read that fell behind.
const RUNS: usize = 3;
/// Asks (reads and wants of any clip) a clip may go unasked before a read lets go of its runs (their frames: up to
/// some 150 MB a run of a 4K clip): longer than a clip waits between its last want and its first read (LOOK jobs).
const IDLE: u64 = 3000;
/// Jobs after the last whose wants named a run that it is read no more (serve's LOOK and AHEAD, with some to spare).
const LAG: u64 = 300;
/// How many jobs have named the frames they will ask (`turn`).
static TURN: AtomicU64 = AtomicU64::new(0);

/// The next job names its frames (`want`).
pub fn turn() {
    TURN.fetch_add(1, Relaxed);
}

/// What a run takes besides its frames: ffmpeg's own.
const FFMPEG: usize = 64 << 20;
/// What all runs together may take (`keep_within`).
static ROOM: AtomicUsize = AtomicUsize::new(2 << 30);

/// The runs of all clips together take at most `bytes` from here on, but for those being read: past it the one asked
/// longest ago is let go of, and its clip decoded again where it is asked again.
pub fn keep_within(bytes: usize) {
    ROOM.store(bytes, Relaxed);
}

/// Frames before the first one wanted that a run's ffmpeg seeks to (its own cut is a frame off now and then; the
/// `select` by timestamp makes the cut).
const MARGIN: f64 = 4.0;
/// ffmpeg's decoding threads (footage.DECODE_THREADS).
const THREADS: &str = "4";
/// What is kept of ffmpeg's last words (its errors, for the message when its frames end early).
const WORDS: usize = 2000;

/// A clip as the true read takes it (sky.source; footage.true_format): its file, the planes' pixel
/// format (ffmpeg's name), size (w, h), bits a sample and the chroma's subsampling (x, y), its range (`full`) and
/// matrix (Kr, Kb), the video's start time (s), the frame rate and frame count OpenCV gives it (the frames' slots and
/// how many), and the render node of the card that decodes it (None: ffmpeg's software decoder).
#[derive(Debug, Clone, Deserialize)]
pub struct Source {
    pub path: String,
    pub pix: String,
    pub size: [u32; 2],
    pub depth: u32,
    pub sub: [u32; 2],
    pub full: bool,
    pub kr: f64,
    pub kb: f64,
    pub start: f64,
    pub fps: f64,
    pub count: u32,
    #[serde(default)]
    pub vaapi: Option<String>,
    /// Its colours worked out as OpenCV's reader does (swscale's whole numbers, up to four levels off), not exactly.
    #[serde(default)]
    pub loose: bool,
}

/// A clip is its file read one way (the runs that serve it).
impl PartialEq for Source {
    fn eq(&self, o: &Self) -> bool {
        self.path == o.path && self.pix == o.pix && self.vaapi == o.vaapi
    }
}

impl Eq for Source {}

impl Hash for Source {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.path.hash(h);
        self.pix.hash(h);
        self.vaapi.hash(h);
    }
}

impl Source {
    /// The whole numbers swscale turns the planes into RGB by (`ff_yuv2rgb_c_init_tables`: the luma's offset and factor, red's
    /// of V, blue's of U, green's of U and of V), where the source is read loosely and swscale takes its quick way.
    pub fn quick(&self) -> Option<[i32; 6]> {
        if !self.loose || self.depth != 8 || self.sub[0] != 2 || self.sub[1] > 2 || self.size[1] % 2 == 1 {
            return None;
        }
        let [rv, bu, gu, gv]: [i64; 4] = match (self.kb * 1e4).round() as i64 {
            722 => [117489, 138438, 13975, 34925],
            593 => [110013, 140363, 12277, 42626],
            870 => [117579, 136230, 16907, 35559],
            1100 => [104448, 132798, 24759, 53109],
            _ => [104597, 132201, 25675, 53279],
        };
        let (y, at, k) = if self.full { (1 << 16, 0, 224) } else { ((255 << 16) / 219, 16 << 16, 255) };
        let k = |c: i64| c * k / 255;
        Some([at * 8, y << 13, k(rv) << 13, k(bu) << 13, -k(gu) << 13, -k(gv) << 13].map(|v: i64| ((v + (1 << 15)) >> 16).clamp(-32768, 32767) as i32))
    }

    /// The chroma planes' size (w, h): the frame's over the subsampling, rounded up.
    pub fn chroma(&self) -> (u32, u32) {
        (self.size[0].div_ceil(self.sub[0].max(1)), self.size[1].div_ceil(self.sub[1].max(1)))
    }

    /// Bytes a sample: 1, or 2 above 8 bits (little endian).
    pub fn sample_bytes(&self) -> usize {
        if self.depth > 8 { 2 } else { 1 }
    }

    /// A frame's bytes: its Y plane, then U, then V.
    pub fn frame_bytes(&self) -> usize {
        let (cw, ch) = self.chroma();
        self.sample_bytes() * (self.size[0] as usize * self.size[1] as usize + 2 * cw as usize * ch as usize)
    }

    /// footage.true_format's `luts`, one after the other, 1 << depth codes each: y, r_v, g_u, g_v, b_u, each
    /// code's share of R, G and B (0..255) worked out in float64 as numpy does and rounded to float32 (R = y[Y] +
    /// r_v[Cr], G = y[Y] + (g_u[Cb] + g_v[Cr]), B = y[Y] + b_u[Cb]).
    pub fn luts(&self) -> Vec<f32> {
        let (kr, kb) = (self.kr, self.kb);
        let kg = 1.0 - kr - kb;
        let q = (1u64 << (self.depth - 8)) as f64;
        let top = ((1u64 << self.depth) - 1) as f64;
        let (oy, ky, oc, kc) = if self.full { (0.0, top, 128.0 * q, top) } else { (16.0 * q, 219.0 * q, 128.0 * q, 224.0 * q) };
        let n = 1usize << self.depth;
        let yy = (0..n).map(|i| 255.0 * (i as f64 - oy) / ky);
        let cc: Vec<f64> = (0..n).map(|i| 255.0 * (i as f64 - oc) / kc).collect();
        let shares = [2.0 * (1.0 - kr), -2.0 * (1.0 - kb) * kb / kg, -2.0 * (1.0 - kr) * kr / kg, 2.0 * (1.0 - kb)];
        let mut out: Vec<f32> = Vec::with_capacity(5 * n);
        out.extend(yy.map(|v| v as f32));
        for k in shares {
            out.extend(cc.iter().map(|&v| (k * v) as f32));
        }
        out
    }
}

/// A clip's frames' timestamps (s from the video's start), in the order they are shown: its packets', as ffprobe
/// reads them without decoding (footage.Clip._true_table).
pub struct Table {
    pts: Vec<f64>,
}

impl Table {
    pub fn new(mut pts: Vec<f64>) -> Table {
        pts.sort_by(f64::total_cmp);
        Table { pts }
    }

    fn probe(src: &Source) -> Result<Table> {
        let out = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0"])
            .arg(&src.path)
            .stdin(Stdio::null())
            .output()
            .with_context(|| format!("{}: ffprobe did not start for its frames' timestamps", src.path))?;
        let text = String::from_utf8_lossy(&out.stdout);
        let pts: Vec<f64> = text.lines().filter_map(|l| l.trim().trim_end_matches(',').parse::<f64>().ok())
            .map(|t| t - src.start).collect();
        if !out.status.success() || pts.is_empty() {
            bail!("{}: ffprobe gives no timestamps of its frames ({})", src.path,
                  String::from_utf8_lossy(&out.stderr).trim().lines().last().unwrap_or("no message"));
        }
        Ok(Table::new(pts))
    }

    /// The frame (its place in the timestamps' order) on screen at clip index `i` of a clip at `fps`: the last whose
    /// timestamp is not past i / fps, by half a frame's leeway (a timestamp a hair off its slot is that slot's).
    pub fn frame(&self, i: u32, fps: f64) -> u32 {
        let t = (i as f64 + 0.5) / fps;
        self.pts.partition_point(|&p| p <= t).saturating_sub(1) as u32
    }

    /// Where a run whose first frame is `j` cuts what comes before it (s from the video's start): halfway between that
    /// frame's timestamp and the one before; None for the first frame (nothing before it).
    pub fn cut(&self, j: u32) -> Option<f64> {
        let j = j as usize;
        (j > 0 && j < self.pts.len()).then(|| 0.5 * (self.pts[j - 1] + self.pts[j]))
    }

    pub fn len(&self) -> usize {
        self.pts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pts.is_empty()
    }
}

/// A frame's planes; None: the run has let go of it, or never comes to it.
type Got = Option<Arc<Vec<u8>>>;

/// What a run has read and where it stands.
struct State {
    /// The frame its pipe gives next.
    next: u32,
    /// Frames read: up to KEPT behind the furthest asked, AHEAD past it.
    frames: VecDeque<(u32, Arc<Vec<u8>>)>,
    /// The furthest frame asked of it (where it starts, before it is asked any).
    asked: u32,
    /// The frames readers stand waiting for, one entry a reader: none of them is let go of, however far ahead others ask.
    waited: Vec<u32>,
    /// Why its frames ended early (ffmpeg's last words), once they have.
    ended: Option<String>,
    /// Let go of: its thread stops, ffmpeg is ended.
    stop: bool,
}

impl State {
    fn at(j: u32) -> State {
        State { next: j, frames: VecDeque::new(), asked: j, waited: Vec::new(), ended: None, stop: false }
    }

    /// The next frame read, kept; those no reader needs any more are let go of (their bytes into `spare` where no job
    /// holds them): more than KEPT behind the furthest asked and before every frame waited for.
    fn take(&mut self, buf: Vec<u8>, spare: &mut Vec<Vec<u8>>) {
        self.frames.push_back((self.next, Arc::new(buf)));
        self.next += 1;
        let from = self.waited.iter().copied().fold(self.asked.saturating_sub(KEPT), u32::min);
        while self.frames.front().is_some_and(|(k, _)| *k < from) {
            spare.extend(self.frames.pop_front().and_then(|(_, f)| Arc::try_unwrap(f).ok()));
        }
    }
}

/// One ffmpeg decoding a clip on from frame `first`, drained by a thread of its own into `state`.
struct Run {
    first: u32,
    /// The turn of the last job that wanted it (or it was started on).
    wanted: AtomicU64,
    state: Mutex<State>,
    moved: Condvar,
    child: Mutex<Option<Child>>,
}

impl Run {
    /// ffmpeg decoding `src`'s planes from frame `j` on (its place in `table`), and the thread that reads them.
    fn start(src: &Source, table: &Table, j: u32) -> Result<Arc<Run>> {
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-nostdin", "-threads", THREADS]);
        if let Some(dev) = &src.vaapi {
            cmd.args(["-hwaccel", "vaapi", "-hwaccel_device", dev]);
        }
        cmd.arg("-copyts");
        let cut = table.cut(j).map(|c| src.start + c);
        if let Some(c) = cut {
            let at = c - MARGIN / src.fps;
            if at > src.start {
                cmd.args(["-seek_timestamp", "1", "-ss", &format!("{at:.6}")]);
            }
        }
        cmd.arg("-i").arg(&src.path);
        cmd.args(["-map", "0:v:0"]);
        if let Some(c) = cut {
            cmd.args(["-vf", &format!("select=gte(t\\,{c:.6})")]);
        }
        cmd.args(["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", &src.pix, "pipe:1"]);
        let mut child = cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
            .with_context(|| format!("{}: ffmpeg did not start for the true read", src.path))?;
        let out = child.stdout.take().context("ffmpeg's pipe")?;
        let words = Arc::new(Mutex::new(String::new()));
        if let Some(mut err) = child.stderr.take() {
            let words = words.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = err.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut w = words.lock().unwrap();
                    w.push_str(&String::from_utf8_lossy(&buf[..n]));
                    if w.len() > 2 * WORDS {
                        let cut = w.len() - WORDS;
                        let cut = (cut..w.len()).find(|&c| w.is_char_boundary(c)).unwrap_or(w.len());
                        w.drain(..cut);
                    }
                }
            });
        }
        let run = Arc::new(Run {
            first: j,
            wanted: AtomicU64::new(TURN.load(Relaxed)),
            state: Mutex::new(State::at(j)),
            moved: Condvar::new(),
            child: Mutex::new(Some(child)),
        });
        let (r, n) = (run.clone(), src.frame_bytes());
        std::thread::spawn(move || {
            if let Err(e) = caught("a clip's reader", || Ok(r.drain(out, n, &words))) {
                r.lost(format!("{e:#}"));
            }
        });
        Ok(run)
    }

    /// The run's thread: frames read from ffmpeg's pipe while it is no more than AHEAD past the furthest asked, those
    /// more than KEPT behind it let go of (their bytes read into again where no job holds them).
    fn drain(&self, mut out: ChildStdout, n: usize, words: &Mutex<String>) {
        let mut spare: Vec<Vec<u8>> = Vec::new();
        loop {
            {
                let mut st = self.state.lock().unwrap();
                while !st.stop && st.next > st.asked.saturating_add(AHEAD) {
                    st = self.moved.wait(st).unwrap();
                }
                if st.stop {
                    break;
                }
            }
            let mut buf = spare.pop().unwrap_or_default();
            buf.resize(n, 0);
            let got = out.read_exact(&mut buf);
            let mut st = self.state.lock().unwrap();
            if let Err(e) = got {
                let w = words.lock().unwrap();
                st.ended = Some(format!("{e}; {}", w.trim().lines().last().unwrap_or("no message")));
                self.moved.notify_all();
                break;
            }
            st.take(buf, &mut spare);
            self.moved.notify_all();
        }
        drop(out);
        self.end();
    }

    /// The run's thread failed: those who wait for its frames are told `why`.
    fn lost(&self, why: String) {
        self.state.clear_poison();
        self.state.lock().unwrap_or_else(|e| e.into_inner()).ended = Some(why);
        self.moved.notify_all();
        self.end();
    }

    /// ffmpeg ended (the run let go of, or its frames over).
    fn end(&self) {
        if let Some(mut c) = self.child.lock().unwrap().take() {
            c.kill().ok();
            c.wait().ok();
        }
    }

    /// Let go of the run: its thread stops (a job reading from it gets None and starts another).
    fn stop(&self) {
        self.state.lock().unwrap().stop = true;
        self.moved.notify_all();
        self.end();
    }

    /// Whether every job that wanted it has read it.
    fn over(&self) -> bool {
        self.wanted.load(Relaxed) + LAG < TURN.load(Relaxed) && self.state.lock().unwrap().waited.is_empty()
    }

    /// The memory it takes: the frames it holds, and ffmpeg.
    fn taken(&self, src: &Source) -> usize {
        self.state.lock().unwrap().frames.len() * src.frame_bytes() + FFMPEG
    }

    /// Whether frame `j` is read here or will be by reading on.
    fn serves(&self, j: u32) -> bool {
        let st = self.state.lock().unwrap();
        !st.stop && (st.frames.iter().any(|(k, _)| *k == j)
            || (st.ended.is_none() && self.first <= j && st.next <= j && j <= st.next.saturating_add(SKIP)))
    }

    /// Frame `j` once read; None when the run let go of it (or never reads it).
    fn get(&self, j: u32, src: &Source) -> Result<Got> {
        let mut st = self.state.lock().unwrap();
        if j > st.asked {
            st.asked = j;
            self.moved.notify_all();
        }
        st.waited.push(j);
        let (got, mut st) = self.wait(st, j, src);
        let mine = st.waited.iter().position(|w| *w == j).expect("noted above");
        st.waited.swap_remove(mine);
        got
    }

    /// Waits for frame `j`, noted as waited for: what [`Run::get`] gives, and the state still held.
    fn wait<'a>(&self, mut st: MutexGuard<'a, State>, j: u32, src: &Source) -> (Result<Got>, MutexGuard<'a, State>) {
        loop {
            if let Some((_, f)) = st.frames.iter().find(|(k, _)| *k == j) {
                let f = f.clone();
                return (Ok(Some(f)), st);
            }
            if st.stop || j < st.next || j < self.first {
                if std::env::var_os("MKR_POST_PROFILE").is_some() {
                    let held = st.frames.front().map(|f| f.0)..st.frames.back().map(|f| f.0 + 1);
                    eprintln!("profile clip let go of frame {j}: run from {} at {} asked {} holding {held:?} stopped {}",
                              self.first, st.next, st.asked, st.stop);
                }
                return (Ok(None), st);
            }
            if let Some(why) = &st.ended {
                let e = anyhow!("{}: frame {j} of {} could not be read (ffmpeg's frames end before it: {why})", src.path,
                      src.count);
                return (Err(e), st);
            }
            st = self.moved.wait(st).unwrap();
        }
    }
}

/// An open clip: its timestamps and its runs, each with when it was last asked (RUN_CLOCK).
struct Clip {
    table: Table,
    runs: Mutex<Vec<(Arc<Run>, u64)>>,
}

/// The runs' clock: each ask of a run (run_for) takes the next tick, under its clip's lock, so the run asked last is
/// always the newest (a clock taken before the lock let a run just started be the oldest and let go of at once).
static RUN_CLOCK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Clip {
    /// A run that has frame `j` or reads on to it, else one started at it: past RUNS the one asked longest ago of the
    /// others let go of for a read (`evict`); a want (not `evict`) starts none then (the read starts it when it comes:
    /// wants far ahead must not let go of the runs the reads are waiting on, start after start), nor where all clips'
    /// runs are `full`.
    fn run_for(&self, src: &Source, j: u32, evict: bool, full: bool) -> Result<Option<Arc<Run>>> {
        let mut runs = self.runs.lock().unwrap();
        let now = RUN_CLOCK.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        runs.retain(|(r, _)| {
            let st = r.state.lock().unwrap();
            !st.stop && st.ended.is_none()          // an ended run serves what it holds to the reads that have it
        });
        let best = runs.iter_mut().filter(|(r, _)| r.serves(j)).max_by_key(|(r, _)| r.state.lock().unwrap().next);
        if let Some((r, used)) = best {
            *used = now;
            if !evict {
                r.wanted.store(TURN.load(Relaxed), Relaxed);
            }
            return Ok(Some(r.clone()));
        }
        if (runs.len() >= RUNS || full) && !evict {
            return Ok(None);
        }
        let run = Run::start(src, &self.table, j)?;
        while runs.len() >= RUNS {
            let Some(old) = runs.iter().enumerate().min_by_key(|(_, (_, used))| *used).map(|(k, _)| k) else { break };
            runs.remove(old).0.stop();
        }
        runs.push((run.clone(), now));
        Ok(Some(run))
    }

    /// Its runs let go of (a clip not asked for a while; its timestamps kept).
    fn stop_runs(&self) {
        for (r, _) in self.runs.lock().unwrap().drain(..) {
            r.stop();
        }
    }

    /// Its runs that go on, each with when it was last asked.
    fn going(&self) -> Vec<(Arc<Run>, u64)> {
        let runs = self.runs.lock().unwrap();
        runs.iter().filter(|(r, _)| !r.state.lock().unwrap().stop).cloned().collect()
    }

    fn running(&self) -> bool {
        !self.runs.lock().unwrap().is_empty()
    }
}

impl Drop for Clip {
    fn drop(&mut self) {
        self.stop_runs();
    }
}

/// The clips opened, each with when it was last asked (read or wanted), and the clock (a tick an ask).
struct Clips {
    clock: u64,
    open: HashMap<Source, (Arc<Clip>, u64)>,
}

static CLIPS: Mutex<Option<Clips>> = Mutex::new(None);

/// Clip `src`, opened (its timestamps probed, outside the lock) the first time, asked now. A read (`read`) lets go of
/// the runs of the clips not asked for IDLE asks (their timestamps kept); a want lets go of nothing (wants run far
/// ahead of the reads, in the jobs' order: letting go by them stopped the runs the reads were waiting on). A read makes
/// room for a run as well where all of them take more than they may (`keep_within`); runs no job will read any more go with
/// either; whether there is none comes with the clip.
fn clip(src: &Source, read: bool) -> Result<(Arc<Clip>, bool)> {
    let known = CLIPS.lock().unwrap().as_ref().is_some_and(|all| all.open.contains_key(src));
    let fresh = if known { None } else { Some(Arc::new(Clip { table: Table::probe(src)?, runs: Mutex::new(Vec::new()) })) };
    let mut all = CLIPS.lock().unwrap();
    let all = all.get_or_insert_with(|| Clips { clock: 0, open: HashMap::new() });
    all.clock += 1;
    let clock = all.clock;
    let entry = match (all.open.get_mut(src), fresh) {
        (Some(e), _) => e,
        (None, Some(c)) => all.open.entry(src.clone()).or_insert((c, clock)),
        (None, None) => bail!("{}: the clip was let go of while it was opened", src.path),
    };
    entry.1 = clock;
    let c = entry.0.clone();
    if read {
        for (old, used) in all.open.values() {
            if clock - used > IDLE && old.running() {
                old.stop_runs();
            }
        }
    }
    let mut runs: Vec<_> = all.open.iter()
        .flat_map(|(s, (clip, _))| {
            let own = Arc::ptr_eq(clip, &c);
            clip.going().into_iter().map(move |(r, used)| (used, r.taken(s), own, r))
        })
        .collect();
    runs.retain(|(.., own, run)| {
        let over = !own && run.over();
        if over {
            run.stop();
        }
        !over
    });
    let mut taken = runs.iter().map(|r| r.1).sum::<usize>();
    let room = ROOM.load(Relaxed);
    if read && taken > room {
        runs.sort_unstable_by_key(|r| r.0);
        for (_, bytes, own, run) in runs {
            if taken <= room {
                break;
            }
            if !own && run.state.lock().unwrap().waited.is_empty() {
                run.stop();
                taken -= bytes;
            }
        }
    }
    Ok((c, taken > room))
}

/// Frame `i` of clip `src`, its planes as ffmpeg gives them (Y, then U, then V: Source::frame_bytes).
pub fn read(src: &Source, i: u32) -> Result<Arc<Vec<u8>>> {
    if i >= src.count {
        bail!("{}: frame {i} is outside 0..{}", src.path, src.count.saturating_sub(1));
    }
    let t0 = std::time::Instant::now();
    let (c, full) = clip(src, true)?;
    let j = c.table.frame(i, src.fps);
    for _ in 0..TRIES {
        let Some(run) = c.run_for(src, j, true, full)? else { unreachable!("a read starts a run where none serves") };
        if let Some(got) = run.get(j, src)? {
            if std::env::var_os("MKR_POST_PROFILE").is_some() {
                eprintln!("profile read clip {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
            }
            return Ok(got);
        }
    }
    bail!("{}: frame {i} was let go of before it was read, {TRIES} times over", src.path)
}

/// Runs a read starts at most for its frame (each let go of before it gave it: the frames read on past it by the reads
/// beside it, or the run let go of for another).
const TRIES: usize = 8;

/// Frame `i` of clip `src` will be read: a run that reads it started now where none will (a job read ahead of its
/// turn names it, so ffmpeg seeks and decodes while the frames before it are drawn). A clip that cannot be opened is
/// left for `read` to say why.
pub fn want(src: &Source, i: u32) {
    if i >= src.count {
        return;
    }
    if let Ok((c, full)) = clip(src, false) {
        let j = c.table.frame(i, src.fps);
        c.run_for(src, j, false, full).ok();
    }
}

#[cfg(test)]
mod tests {
    use super::{KEPT, Source, State, Table};

    fn source(depth: u32, full: bool) -> Source {
        Source {
            path: "c.mp4".into(), pix: "yuv420p".into(), size: [5, 3], depth, sub: [2, 2], full, kr: 0.2126, kb: 0.0722,
            start: 0.0, fps: 30.0, count: 10, vaapi: None, loose: false,
        }
    }

    #[test]
    fn a_frame_holds_its_planes_and_the_luts_hold_every_code() {
        let s = source(8, false);
        assert_eq!(s.chroma(), (3, 2));
        assert_eq!(s.frame_bytes(), 15 + 2 * 6);
        assert_eq!(source(10, false).frame_bytes(), 2 * (15 + 2 * 6));
        let l = s.luts();
        assert_eq!(l.len(), 5 * 256);
        assert_eq!(l[16], 0.0);                           // limited range: Y 16 is black, 235 white
        assert_eq!(l[235], 255.0);
        assert_eq!(l[256 + 128], 0.0);                    // no chroma at 128
        let f = source(8, true).luts();
        assert_eq!((f[0], f[255]), (0.0, 255.0));
    }

    #[test]
    fn a_frame_is_picked_by_its_timestamp() {
        // decode order, a slot skipped (no frame at 4 / 30) and one a hair off its slot
        let t = Table::new(vec![0.0, 3.0 / 30.0, 1.0 / 30.0, 2.0 / 30.0, 5.0 / 30.0, 6.0001 / 30.0]);
        let got: Vec<u32> = (0..8).map(|i| t.frame(i, 30.0)).collect();
        assert_eq!(got, vec![0, 1, 2, 3, 3, 4, 5, 5]);    // the skipped slot holds the frame before; past the end, the last
        assert_eq!(t.cut(0), None);
        assert!((t.cut(4).unwrap() - 4.0 / 30.0).abs() < 1e-9);
    }

    #[test]
    fn a_frame_waited_for_is_kept_until_it_is_read() {
        let mut st = State::at(0);
        let mut spare = Vec::new();
        // two readers on 5 and 9 while a third asks far ahead
        (st.asked, st.waited) = (40, vec![9, 5, 40]);
        for _ in 0..20 {
            st.take(vec![0], &mut spare);
        }
        let held = |st: &State| st.frames.iter().map(|f| f.0).collect::<Vec<_>>();
        assert_eq!(held(&st), (5..20).collect::<Vec<_>>());
        // both have read: what lies behind goes with the next frame
        st.waited = vec![40];
        for _ in 20..=40 {
            st.take(vec![0], &mut spare);
        }
        assert_eq!(held(&st), (40 - KEPT..=40).collect::<Vec<_>>());
    }
}
