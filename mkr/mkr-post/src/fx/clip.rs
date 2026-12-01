//! Clips mkr-post decodes itself, as mkmmd.footage's true read decodes them (Clip.frame(i, true=True)): ffmpeg hands
//! over each frame's own planes (`-f rawvideo` in the clip's own pixel format, nothing converted; seeking half a frame
//! before a frame's time, so it is the frame OpenCV calls by that index), and the GPU turns them into RGB by the clip's
//! own matrix and range (`Source::luts`; shaders/fx_sky.wgsl `yuv`: mkmmd.footage.yuv_rgb). One long-lived ffmpeg a
//! clip, read on in order and started again only on a jump back or more than SKIP frames ahead, as the true read does;
//! on the card's decoder (`-hwaccel vaapi`) where mkmmd.gpufx.sky asks for it (an H.264 clip: the card gives the very
//! planes the software decoder does). The frames last read are kept for the jobs read beside this one (the reader
//! threads take a few jobs at a time, not always in order).

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// Frames read on rather than starting ffmpeg again at the frame (mkmmd.footage.SKIP: a start decodes on from the key
/// frame before).
pub const SKIP: u32 = 120;
/// Frames kept a clip, the last read (the jobs read ahead of the one on the GPU: main.rs AHEAD).
const KEPT: usize = 8;
/// Clips open at once (an ffmpeg each, with its own frames); the one asked longest ago is let go of first.
const OPEN: usize = 6;
/// ffmpeg's decoding threads (mkmmd.footage.DECODE_THREADS).
const THREADS: &str = "4";
/// What is kept of ffmpeg's last words (its errors, for the message when its frames end early).
const WORDS: usize = 2000;

/// A clip as the true read takes it (mkmmd.gpufx.sky.source; mkmmd.footage.true_format): its file, the planes' pixel
/// format (ffmpeg's name), size (w, h), bits a sample and the chroma's subsampling (x, y), its range (`full`) and
/// matrix (Kr, Kb), the video's start time (s), the frame rate and frame count OpenCV gives it (the seek's and the
/// frames'), and the render node of the card that decodes it (None: ffmpeg's software decoder).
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
}

/// A clip is its file read one way (the reader that serves it).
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

    /// mkmmd.footage.true_format's `luts`, one after the other, 1 << depth codes each: y, r_v, g_u, g_v, b_u, each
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

/// A running ffmpeg: its pipe, and its last words as a thread of its own drains them.
struct Running {
    child: Child,
    out: ChildStdout,
    words: Arc<Mutex<String>>,
}

/// One clip's ffmpeg and the frames it gave last.
struct Reader {
    run: Option<Running>,
    /// The frame ffmpeg's pipe gives next.
    next: u32,
    kept: VecDeque<(u32, Arc<Vec<u8>>)>,
}

impl Reader {
    fn stop(&mut self) {
        if let Some(mut r) = self.run.take() {
            drop(r.out);
            r.child.kill().ok();
            r.child.wait().ok();
        }
    }

    /// ffmpeg decoding `src`'s planes from frame `i` on (mkmmd.footage.Clip._true_open's command).
    fn start(&mut self, src: &Source, i: u32) -> Result<()> {
        self.stop();
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-v", "error", "-nostdin", "-threads", THREADS]);
        if let Some(dev) = &src.vaapi {
            cmd.args(["-hwaccel", "vaapi", "-hwaccel_device", dev]);
        }
        if i > 0 {
            let at = src.start + (i as f64 - 0.5) / src.fps;
            cmd.args(["-seek_timestamp", "1", "-ss", &format!("{at:.6}")]);
        }
        cmd.arg("-i").arg(&src.path);
        cmd.args(["-map", "0:v:0", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", &src.pix, "pipe:1"]);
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
        self.run = Some(Running { child, out, words });
        self.next = i;
        Ok(())
    }

    /// Frame `i` of `src`: kept, or read on from where ffmpeg is (started again at `i` on a jump back or far ahead).
    fn frame(&mut self, src: &Source, i: u32) -> Result<Arc<Vec<u8>>> {
        if let Some((_, f)) = self.kept.iter().find(|(k, _)| *k == i) {
            return Ok(f.clone());
        }
        if self.run.is_none() || !(self.next <= i && i <= self.next.saturating_add(SKIP)) {
            self.start(src, i)?;
        }
        let n = src.frame_bytes();
        while self.next <= i {
            // the oldest kept frame's bytes again when no job holds them any more
            let mut buf = if self.kept.len() >= KEPT {
                let (_, old) = self.kept.pop_front().unwrap();
                Arc::try_unwrap(old).unwrap_or_default()
            } else {
                Vec::new()
            };
            buf.resize(n, 0);
            let run = self.run.as_mut().unwrap();
            if let Err(e) = run.out.read_exact(&mut buf) {
                run.child.kill().ok();
                run.child.wait().ok();
                let words = run.words.lock().unwrap().trim().lines().last().unwrap_or("no message").to_string();
                let k = self.next;
                self.stop();
                bail!("{}: frame {k} of {} could not be read (ffmpeg's frames end before it: {e}; {words})", src.path,
                      src.count);
            }
            self.kept.push_back((self.next, Arc::new(buf)));
            self.next += 1;
        }
        Ok(self.kept.back().unwrap().1.clone())
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The open readers, each with when it was last asked (the readers' clock).
struct Readers {
    clock: u64,
    open: HashMap<Source, (Arc<Mutex<Reader>>, u64)>,
}

static READERS: Mutex<Option<Readers>> = Mutex::new(None);

/// Frame `i` of clip `src`, its planes as ffmpeg gives them (Y, then U, then V: Source::frame_bytes).
pub fn read(src: &Source, i: u32) -> Result<Arc<Vec<u8>>> {
    if i >= src.count {
        bail!("{}: frame {i} is outside 0..{}", src.path, src.count.saturating_sub(1));
    }
    let t0 = std::time::Instant::now();
    let reader = {
        let mut all = READERS.lock().unwrap();
        let all = all.get_or_insert_with(|| Readers { clock: 0, open: HashMap::new() });
        all.clock += 1;
        let clock = all.clock;
        let entry = all.open.entry(src.clone())
            .or_insert_with(|| (Arc::new(Mutex::new(Reader { run: None, next: 0, kept: VecDeque::new() })), 0));
        entry.1 = clock;
        let r = entry.0.clone();
        while all.open.len() > OPEN {
            // let go of the one asked longest ago: stopped once the last job reading it is done with it
            let Some(k) = all.open.iter().min_by_key(|(_, (_, used))| *used).map(|(k, _)| k.clone()) else { break };
            all.open.remove(&k);
        }
        r
    };
    let got = reader.lock().unwrap().frame(src, i)?;
    if std::env::var_os("MKR_POST_PROFILE").is_some() {
        eprintln!("profile read clip {:.2} ms", t0.elapsed().as_secs_f64() * 1e3);
    }
    Ok(got)
}

#[cfg(test)]
mod tests {
    use super::Source;

    fn source(depth: u32, full: bool) -> Source {
        Source {
            path: "c.mp4".into(), pix: "yuv420p".into(), size: [5, 3], depth, sub: [2, 2], full, kr: 0.2126, kb: 0.0722,
            start: 0.0, fps: 30.0, count: 10, vaapi: None,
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
}
