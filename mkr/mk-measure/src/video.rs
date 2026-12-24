//! A video file as frames of plain bytes: what `ffprobe` says of it, and an `ffmpeg` child that decodes, filters and pipes.

use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde_json::Value;

use crate::usage;

/// Two wanted frames further apart than this are read by two runs, the second one seeking: about the longest an encoder
/// leaves between two pictures a decoder can start at.
const FAR: usize = 250;
/// Runs of `ffmpeg` at a time, each with threads of its own.
const RUNS: usize = 4;

pub struct Video {
    pub path: PathBuf,
    /// width and height as shown (a phone's turned clip is turned)
    pub size: [usize; 2],
    pub fps: f64,
    /// how many frames the file says it has
    pub said: Option<usize>,
    pub sound: bool,
    /// whether frame `k` is known to stand at `k / fps`, so that a run may start in the middle
    steady: bool,
    /// the graphics card that decodes, when it is asked to
    card: Option<String>,
}

fn number(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.parse().ok())
}

/// `60/1` as a number.
fn rate(v: &Value) -> Option<f64> {
    let (a, b) = v.as_str()?.split_once('/')?;
    let r = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
    (r.is_finite() && r > 0.0).then_some(r)
}

fn ffprobe(path: &Path, ask: &[&str]) -> Result<Value> {
    let out = Command::new("ffprobe").args(["-v", "error", "-of", "json"]).args(ask).arg(path).stdin(Stdio::null()).output();
    let out = out.context("ffprobe did not start")?;
    let said = String::from_utf8_lossy(&out.stderr);
    ensure!(out.status.success(), "{}: ffprobe cannot read it ({})", path.display(), said.trim());
    Ok(serde_json::from_slice(&out.stdout)?)
}

impl Video {
    pub fn open(path: &Path) -> Result<Video> {
        if !path.is_file() {
            return Err(usage(format_args!("{}: no such file", path.display())));
        }
        let ask = "stream=codec_type,width,height,start_time,avg_frame_rate,r_frame_rate,nb_frames:stream_disposition=attached_pic\
                   :stream_side_data=rotation:format=format_name";
        let doc = ffprobe(path, &["-show_entries", ask])?;
        let streams = doc["streams"].as_array().map(Vec::as_slice).unwrap_or_default();
        let of = |kind: &str| streams.iter().find(|s| s["codec_type"] == kind && s["disposition"]["attached_pic"] != 1);
        let v = of("video").with_context(|| format!("{}: it has no picture", path.display()))?;
        let side = |k: &str| v[k].as_u64().filter(|n| *n > 0).map(|n| n as usize);
        let (Some(w), Some(h)) = (side("width"), side("height")) else { bail!("{}: ffprobe gives no size", path.display()) };
        let turned = v["side_data_list"].as_array().into_iter().flatten().find_map(|d| number(&d["rotation"]));
        let turned = turned.is_some_and(|r| (r / 90.0).round() as i64 % 2 != 0);
        let (mean, base) = (rate(&v["avg_frame_rate"]), rate(&v["r_frame_rate"]));
        let fps = mean.or(base).with_context(|| format!("{}: ffprobe gives no frame rate", path.display()))?;
        let format = doc["format"]["format_name"].as_str().unwrap_or_default();
        Ok(Video {
            path: path.into(),
            size: if turned { [h, w] } else { [w, h] },
            fps,
            said: number(&v["nb_frames"]).map(|n| n as usize),
            sound: of("audio").is_some(),
            steady: mean == base && number(&v["start_time"]) == Some(0.0) && format.contains("mp4"),
            card: None,
        })
    }

    /// Has the graphics card decode from here on: the same frames, bit for bit, for a fifth of the processor's time. It takes
    /// the GPU lock for the rest of the process, waiting for it in turn.
    pub fn on_the_card(&mut self) -> Result<()> {
        let card = mk_base::config::load()?.vaapi_device;
        if !Path::new(&card).exists() {
            return Err(usage(format_args!("--card: no device {card} (the config's vaapi_device, MK_VAAPI_DEVICE)")));
        }
        mkr_gpulock::hold()?;
        self.card = Some(card);
        Ok(())
    }

    /// How many frames it has: what the file says, else its packets counted.
    pub fn count(&self) -> Result<usize> {
        if let Some(n) = self.said {
            return Ok(n);
        }
        let ask = ["-select_streams", "v:0", "-count_packets", "-show_entries", "stream=nb_read_packets"];
        let doc = ffprobe(&self.path, &ask)?;
        let n = number(&doc["streams"][0]["nb_read_packets"]);
        n.map(|n| n as usize).with_context(|| format!("{}: its frames cannot be counted", self.path.display()))
    }

    /// Every frame from the first on, as RGB of `size`, its pixels averaged by area.
    pub fn shrunk(&self, [w, h]: [usize; 2]) -> Result<Pipe> {
        self.pipe(&[], &["-map", "0:v:0", "-vf", &format!("scale={w}:{h}:flags=area,format=rgb24")], w * h * 3)
    }

    /// `ffmpeg` on this file with these options before and after `-i`, its raw output cut into pieces of `piece` bytes.
    pub fn pipe(&self, before: &[&str], after: &[&str], piece: usize) -> Result<Pipe> {
        let card = self.card.as_deref().map(|c| ["-hwaccel", "vaapi", "-hwaccel_device", c]);
        let mut child = Command::new("ffmpeg")
            .args(["-v", "error", "-nostdin"])
            .args(card.iter().flatten())
            .args(before)
            .arg("-i")
            .arg(&self.path)
            .args(after)
            .args(["-f", if after.contains(&"-vn") { "f32le" } else { "rawvideo" }, "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("ffmpeg did not start")?;
        let (Some(out), Some(mut err)) = (child.stdout.take(), child.stderr.take()) else { bail!("ffmpeg has no pipes") };
        let words = std::thread::spawn(move || {
            let mut said = Vec::new();
            let _ = err.read_to_end(&mut said);
            String::from_utf8_lossy(&said).into_owned()
        });
        Ok(Pipe { child, out, words: Some(words), said: String::new(), piece, path: self.path.clone() })
    }

    /// Hands over the `wanted` frames as RGB of `size`, each once, in no order; `cut` (left, top, width, height) keeps a part
    /// of the picture first.
    pub fn frames(
        &self, wanted: &[usize], cut: Option<[usize; 4]>, size: [usize; 2], give: impl Fn(usize, &[u8]) -> Result<()> + Sync,
    ) -> Result<()> {
        let mut wanted = wanted.to_vec();
        wanted.sort_unstable();
        wanted.dedup();
        if let (Some(n), Some(last)) = (self.said, wanted.last())
            && *last >= n
        {
            return Err(usage(format_args!("frame {last}: {} has the frames 0 to {}", self.path.display(), n.saturating_sub(1))));
        }
        let mut runs: Vec<&[usize]> = wanted.chunk_by(|a, b| !self.steady || b - a <= FAR).collect();
        runs.sort_by_key(|r| std::cmp::Reverse(r[r.len() - 1] - r[0]));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(RUNS.min(runs.len().max(1))).build()?;
        pool.install(|| runs.into_par_iter().try_for_each(|run| self.stretch(run, cut, size, &give)))
    }

    /// The frames `run`, ascending, by one `ffmpeg`.
    fn stretch(
        &self, run: &[usize], cut: Option<[usize; 4]>, [w, h]: [usize; 2], give: &(impl Fn(usize, &[u8]) -> Result<()> + Sync),
    ) -> Result<()> {
        let first = if self.steady { run[0] } else { 0 };
        let near: Vec<String> = run
            .chunk_by(|a, b| b - a == 1)
            .map(|r| format!("between(n,{},{})", r[0] - first, r[r.len() - 1] - first))
            .collect();
        let mut chain = format!("select='{}'", near.join("+"));
        let [_, _, cw, _] = cut.unwrap_or([0, 0, self.size[0], self.size[1]]);
        if let Some([x, y, cw, ch]) = cut {
            chain += &format!(",crop={cw}:{ch}:{x}:{y}:exact=1");
        }
        chain += &format!(",scale={w}:{h}:flags={},format=rgb24", if w < cw { "area" } else { "bicubic" });
        // half a frame early, so that rounding never loses the first
        let seek = format!("{:.6}", (first as f64 - 0.5) / self.fps);
        let before: &[&str] = if first > 0 { &["-ss", &seek] } else { &[] };
        let count = run.len().to_string();
        let after = ["-map", "0:v:0", "-vf", &chain, "-fps_mode", "passthrough", "-frames:v", &count];
        let mut pipe = self.pipe(before, &after, w * h * 3)?;
        let mut px = vec![0; w * h * 3];
        for f in run {
            if !pipe.next(&mut px)? {
                return Err(usage(format_args!("frame {f}: {} ends before it", self.path.display())));
            }
            give(*f, &px)?;
        }
        Ok(())
    }
}

/// A running `ffmpeg`; it is stopped when this is dropped.
pub struct Pipe {
    child: Child,
    out: ChildStdout,
    words: Option<JoinHandle<String>>,
    said: String,
    piece: usize,
    path: PathBuf,
}

impl Pipe {
    /// The next piece into `into`; false at the end.
    pub fn next(&mut self, into: &mut [u8]) -> Result<bool> {
        let got = self.some(&mut into[..self.piece])?;
        if got == self.piece {
            return Ok(true);
        }
        self.end()?;
        ensure!(got == 0, "{}: ffmpeg stopped in the middle of a frame", self.path.display());
        Ok(false)
    }

    /// As many of the next bytes as fit into `into`; fewer only at the end.
    pub fn some(&mut self, into: &mut [u8]) -> Result<usize> {
        let mut got = 0;
        while got < into.len() {
            match self.out.read(&mut into[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(e.into()),
            }
        }
        Ok(got)
    }

    /// Waits for the end; what `ffmpeg` wrote beside the frames.
    pub fn end(&mut self) -> Result<&str> {
        let ended = self.child.wait()?;
        if let Some(said) = self.words.take().and_then(|w| w.join().ok()) {
            self.said = said;
        }
        ensure!(ended.success(), "{}: ffmpeg could not read it ({})", self.path.display(), self.said.trim());
        Ok(&self.said)
    }
}

impl Drop for Pipe {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
