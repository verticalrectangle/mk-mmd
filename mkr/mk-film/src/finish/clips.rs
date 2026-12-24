//! The videos a film's effects show: what ffprobe says of one, a frame of it as RGB, and that frame fitted into a picture.
//! Grade C: a frame's colours as OpenCV's reader works them out, to a level or two.

use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};

use anyhow::{Context, Result, anyhow, bail};
use mk_base::np::rint;
use mkr_post::fx::clip::{self, Source};
use mkr_post::fx::footage::Make;
use rayon::prelude::*;
use serde_json::Value;

use crate::fx::run::{Clip, Shot};

pub const VIDEOS: [&str; 11] = ["mp4", "mov", "m4v", "mkv", "webm", "avi", "mpg", "mpeg", "mts", "m2ts", "ogv"];
/// (Kr, Kb) by ffprobe's name.
const MATRICES: [(&str, f64, f64); 6] = [
    ("bt709", 0.2126, 0.0722),
    ("smpte170m", 0.299, 0.114),
    ("bt470bg", 0.299, 0.114),
    ("bt2020nc", 0.2627, 0.0593),
    ("smpte240m", 0.212, 0.087),
    ("fcc", 0.30, 0.11),
];
const CONVERT: &str = "`ffmpeg -i IN -c:v libx264 -crf 12 -pix_fmt yuv420p -colorspace bt709 OUT.mp4`";
const TONEMAP: &str = "`ffmpeg -i IN -vf zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,\
                       zscale=t=bt709:m=bt709:r=tv,format=yuv420p -c:v libx264 -crf 12 -colorspace bt709 OUT.mp4`";

/// Whether `name` is a file (a path, or a video's ending) rather than an asset.
pub fn is_file(name: &str) -> bool {
    name.contains(['/', '\\', '~']) || is_video(Path::new(name))
}

pub fn is_video(p: &Path) -> bool {
    p.extension().is_some_and(|e| VIDEOS.contains(&e.to_string_lossy().to_lowercase().as_str()))
}

/// What ffprobe says of a file: its first video stream, and how many seconds it lasts.
fn probe(path: &Path) -> Result<(Value, Option<f64>)> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let said = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries"])
        .arg(
            "stream=codec_name,pix_fmt,width,height,color_space,color_range,color_transfer,start_time,avg_frame_rate,\
             r_frame_rate,nb_frames,duration:stream_side_data=rotation:format=duration",
        )
        .args(["-of", "json"])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .with_context(|| format!("{name}: ffprobe did not start"))?;
    let doc: Value = serde_json::from_slice(&said.stdout).unwrap_or_default();
    match doc["streams"].get(0) {
        Some(s) if said.status.success() => Ok((s.clone(), number(&doc["format"]["duration"]))),
        _ => bail!("{name}: ffprobe finds no video stream in it ({})", String::from_utf8_lossy(&said.stderr).trim()),
    }
}

fn number(v: &Value) -> Option<f64> {
    v.as_f64().or_else(|| v.as_str()?.parse().ok())
}

/// `30000/1001`.
fn rate(v: &Value) -> Option<f64> {
    let (a, b) = v.as_str()?.split_once('/')?;
    let r = a.parse::<f64>().ok()? / b.parse::<f64>().ok()?;
    Some(r).filter(|r| r.is_finite() && *r > 0.0)
}

/// `yuv420p10le`: its bits, its chroma's subsampling, whether it is of the full range.
fn planar(pix: &str) -> Option<(u32, [u32; 2], bool)> {
    let rest = pix.strip_prefix("yuv")?;
    let (full, rest) = rest.strip_prefix('j').map_or((false, rest), |r| (true, r));
    let (sub, rest) = rest.split_once('p')?;
    let sub = match sub {
        "420" => [2, 2],
        "422" => [2, 1],
        "444" => [1, 1],
        _ => return None,
    };
    let depth = match rest {
        "" => 8,
        r => r.strip_suffix("le")?.parse().ok().filter(|d| [9, 10, 12, 14, 16].contains(d))?,
    };
    Some((depth, sub, full))
}

/// The source of a video read exactly (`loose` false) or as OpenCV reads it. `card`: the render node that may decode it.
fn sources(path: &Path, card: Option<&str>) -> Result<[Source; 2]> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let (s, lasts) = probe(path)?;
    let word = |k: &str| s[k].as_str().unwrap_or_default();
    let pix = word("pix_fmt");
    let Some((depth, sub, jpeg)) = planar(pix) else {
        let what = if pix.is_empty() { "unknown" } else { pix };
        bail!("{name}: its pixel format {what} is not planar YUV (4:2:0, 4:2:2, 4:4:4): convert it, for one {CONVERT}");
    };
    if ["smpte2084", "arib-std-b67"].contains(&word("color_transfer")) {
        bail!("{name}: it is HDR ({}), which mk does not decode: tone-map it to BT.709 first, for one {TONEMAP}", word("color_transfer"));
    }
    let side = |k: &str| number(&s[k]).unwrap_or(0.0) as u32;
    let mut size = [side("width"), side("height")];
    let turn = s["side_data_list"].as_array().into_iter().flatten().find_map(|d| number(&d["rotation"])).unwrap_or(0.0);
    if rint(turn) as i64 % 180 != 0 {
        size.reverse();
    }
    let guess = rate(&s["r_frame_rate"]);
    let mean = rate(&s["avg_frame_rate"]);
    let fps = match (guess, mean) {
        (Some(g), Some(m)) if m < 70.0 && g > 210.0 => m,
        (g, m) => g.or(m).unwrap_or(0.0),
    };
    let count = number(&s["nb_frames"]).filter(|n| *n > 0.0).or_else(|| {
        let lasts = lasts.or_else(|| number(&s["duration"]))?;
        Some((lasts * fps + 0.5).floor())
    });
    let count = count.unwrap_or(0.0) as u32;
    if fps <= 0.0 || count == 0 || size.contains(&0) {
        bail!("{}: no frame rate, frame count or size in it ({fps} fps, {count} frames, {}x{})", path.display(), size[0], size[1]);
    }
    let space = word("color_space");
    let tagged = !["", "unknown", "unspecified", "reserved"].contains(&space);
    let space = if tagged { space } else if size[0] >= 1280 || size[1] > 576 { "bt709" } else { "smpte170m" };
    let matrix = |name: &str| MATRICES.iter().find(|m| m.0 == name);
    let Some(exact) = matrix(space) else {
        let known: Vec<_> = MATRICES.iter().map(|m| m.0).collect();
        bail!("{name}: its matrix {space} is none mk knows ({}): convert it, for one {CONVERT}", known.join(", "));
    };
    // OpenCV takes an untagged video's as BT.601
    let loose = if tagged { exact } else { &MATRICES[1] };
    let of = |m: &(&str, f64, f64), loose: bool| Source {
        path: path.to_string_lossy().into_owned(),
        pix: pix.to_owned(),
        size,
        depth,
        sub,
        full: jpeg || ["pc", "jpeg"].contains(&word("color_range")),
        kr: m.1,
        kb: m.2,
        start: number(&s["start_time"]).unwrap_or(0.0),
        fps,
        count,
        // the card gives an H.264 video the very planes the software gives
        vaapi: card.filter(|_| word("codec_name") == "h264").map(str::to_owned),
        loose,
    };
    Ok([of(exact, false), of(loose, true)])
}

/// The video at `path`, with the grey video beside it that says where it shows (`<stem>.matte.<ending>`) if it is there.
pub fn open(path: &Path, card: Option<&str>) -> Result<Clip> {
    let [source, opencv] = sources(path, card)?;
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let ending = path.extension().unwrap_or_default().to_string_lossy();
    let beside = path.with_file_name(format!("{}.matte.{ending}", path.file_stem().unwrap_or_default().to_string_lossy()));
    let matte = if beside.is_file() {
        let [_, m] = sources(&beside, card)?;
        if (m.size, m.count) != (source.size, source.count) {
            bail!("{} is {}x{}, {} frames; its clip {}x{}, {}: a matte is its clip's size and length",
                  beside.file_name().unwrap_or_default().to_string_lossy(), m.size[0], m.size[1], m.count, source.size[0],
                  source.size[1], source.count);
        }
        Some(m)
    } else {
        None
    };
    Ok(Clip { name, source, opencv, matte })
}

/// Frame `index` of a video, RGB, 8 bits.
pub fn rgb(s: &Source, index: u32) -> Result<Vec<u8>> {
    let planes = clip::read(s, index)?;
    let [w, h] = s.size.map(|v| v as usize);
    let (cw, ch) = s.chroma();
    let (cw, ch) = (cw as usize, ch as usize);
    let sample = |i: usize| -> usize {
        if s.depth > 8 { usize::from(u16::from_le_bytes([planes[2 * i], planes[2 * i + 1]])) } else { usize::from(planes[i]) }
    };
    let [sx, sy] = s.sub.map(|v| v as usize);
    let mut out = vec![0; w * h * 3];
    if let Some([oy, ky, rv, bu, gu, gv]) = s.quick() {
        out.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, row)| {
            for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let at = w * h + ((y & !1) / sy) * cw + x / 2;
                let part = |v: usize, by: i32| ((sample(v) as i32 * 8 - 1024) * by) >> 16;
                let l = ((sample(y * w + x) as i32 * 8 - oy) * ky) >> 16;
                let (u, v) = (at, at + cw * ch);
                let c = [l + part(v, rv), l + part(u, gu) + part(v, gv), l + part(u, bu)];
                p.copy_from_slice(&c.map(|c| c.clamp(0, 255) as u8));
            }
        });
    } else {
        let (tab, n) = (s.luts(), 1 << s.depth);
        out.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, row)| {
            for (x, p) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let at = w * h + (y / sy) * cw + x / sx;
                let (l, u, v) = (tab[sample(y * w + x)], sample(at), sample(at + cw * ch));
                let c = [l + tab[n + v], l + (tab[2 * n + u] + tab[3 * n + v]), l + tab[4 * n + u]];
                p.copy_from_slice(&c.map(|c| c.round_ties_even().clamp(0.0, 255.0) as u8));
            }
        });
    }
    Ok(out)
}

/// The share each of a row's `m` pixels has in each of the `n` it is resized to: the first, and the weights from there on.
type Shares = Vec<(usize, Vec<f32>)>;

fn area(n: usize, m: usize) -> Shares {
    let k = m as f64 / n as f64;
    let one = |i: usize| {
        let (a, b) = (i as f64 * k, ((i + 1) as f64 * k).min(m as f64));
        let first = (a + 1e-9) as usize;
        let last = ((b - 1e-9).ceil() as usize).clamp(first + 1, m);
        (first, (first..last).map(|j| ((b.min((j + 1) as f64) - a.max(j as f64)) / (b - a)) as f32).collect())
    };
    (0..n).map(one).collect()
}

/// The four pixels round each by OpenCV's cubic (a = -0.75), the edges held.
fn cubic(n: usize, m: usize) -> Shares {
    let k = m as f64 / n as f64;
    let one = |i: usize| {
        let x = (i as f64 + 0.5) * k - 0.5;
        let at = x.floor();
        let (f, a) = ((x - at) as f32, -0.75f32);
        let w0 = ((a * (f + 1.0) - 5.0 * a) * (f + 1.0) + 8.0 * a) * (f + 1.0) - 4.0 * a;
        let w1 = ((a + 2.0) * f - (a + 3.0)) * f * f + 1.0;
        let w2 = ((a + 2.0) * (1.0 - f) - (a + 3.0)) * (1.0 - f) * (1.0 - f) + 1.0;
        let first = (at as isize - 1).clamp(0, m as isize - 1) as usize;
        let mut w = vec![0.0; (m - first).min(4)];
        for (d, v) in [w0, w1, w2, 1.0 - w0 - w1 - w2].into_iter().enumerate() {
            let j = (at as isize - 1 + d as isize).clamp(0, m as isize - 1) as usize;
            w[j - first] += v;
        }
        (first, w)
    };
    (0..n).map(one).collect()
}

fn nearest(n: usize, m: usize) -> Shares {
    (0..n).map(|i| (((i * m) / n).min(m - 1), vec![1.0])).collect()
}

/// `rgb` resampled by the shares of its columns and of its rows, 0..255.
fn resampled(rgb: &[u8], w: usize, across: &Shares, down: &Shares) -> Vec<f32> {
    let row = across.len() * 3;
    let mut wide = vec![0.0f32; row * (rgb.len() / (w * 3))];
    wide.par_chunks_exact_mut(row).zip(rgb.par_chunks_exact(w * 3)).for_each(|(out, src)| {
        for (p, (first, by)) in out.as_chunks_mut::<3>().0.iter_mut().zip(across) {
            for (k, px) in by.iter().zip(src[first * 3..].as_chunks::<3>().0.iter()) {
                (0..3).for_each(|c| p[c] += k * f32::from(px[c]));
            }
        }
    });
    let mut out = vec![0.0f32; row * down.len()];
    out.par_chunks_exact_mut(row).zip(down).for_each(|(out, (first, by))| {
        for (k, src) in by.iter().zip(wide[first * row..].chunks_exact(row)) {
            out.iter_mut().zip(src).for_each(|(o, v)| *o += k * v);
        }
    });
    out
}

/// A picture made smaller, each pixel the mean of those under it: 0..255.
pub fn by_area(rgb: &[u8], [w, h]: [usize; 2], [nw, nh]: [usize; 2]) -> Vec<f32> {
    resampled(rgb, w, &area(nw, w), &area(nh, h))
}

/// Makes frames of videos before their turn, on threads of its own, as long as those not yet taken fit in `room` bytes.
pub struct Ahead {
    room: usize,
    used: Mutex<usize>,
    freed: Condvar,
    /// The frames asked for, in their order, to the threads that make them.
    asked: LazyLock<Sender<Arc<Frame>>>,
}

/// Threads that make frames ahead.
const MAKERS: usize = 6;

impl Ahead {
    pub fn new(room: u64) -> Arc<Ahead> {
        Arc::new(Ahead { room: room as usize, used: Mutex::new(0), freed: Condvar::new(), asked: LazyLock::new(makers) })
    }

    fn free(&self, bytes: usize) {
        *lock(&self.used) -= bytes;
        self.freed.notify_all();
    }
}

/// The makers started: threads of their own, not a pool's, for one that waits for its frame's rows must not take up another
/// frame meanwhile.
fn makers() -> Sender<Arc<Frame>> {
    let (tx, rx) = channel::<Arc<Frame>>();
    let rx = Arc::new(Mutex::new(rx));
    for _ in 0..MAKERS {
        let rx = rx.clone();
        std::thread::spawn(move || loop {
            let next = lock(&rx).recv();
            let Ok(frame) = next else { break };
            frame.early();
        });
    }
    tx
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// How far a frame made ahead is.
enum Stage {
    /// Nobody makes it yet.
    Asked,
    Making,
    /// Made; its bytes are counted in the room.
    Made(Result<Vec<u8>>),
    /// Read, or made by who read it.
    Taken,
}

/// A frame of a video fitted into a picture of `to`, made when it is read or shortly before.
#[derive(Clone)]
pub struct Fitted(Arc<Frame>);

struct Frame {
    source: Source,
    to: [u32; 2],
    how: Shot<'static>,
    bytes: usize,
    ahead: Arc<Ahead>,
    stage: Mutex<Stage>,
    made: Condvar,
}

/// All it depends on, and nothing of how far it is.
impl std::fmt::Debug for Fitted {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Frame { source, to, how, .. } = &*self.0;
        f.debug_struct("Fitted").field("source", source).field("to", to).field("how", how).finish()
    }
}

impl Fitted {
    pub fn new(source: Source, to: [u32; 2], how: Shot<'static>, ahead: Arc<Ahead>) -> Fitted {
        let bytes = to[0] as usize * to[1] as usize * 3;
        Fitted(Arc::new(Frame { source, to, how, bytes, ahead, stage: Mutex::new(Stage::Asked), made: Condvar::new() }))
    }
}

impl Frame {
    fn make(&self) -> Result<Vec<u8>> {
        Ok(fitted(&rgb(&self.source, self.how.index)?, self.source.size, self.to, &self.how).0)
    }

    /// Made on a thread of `ahead`, once there is room; not when who reads it was there first.
    fn early(&self) {
        let mut used = lock(&self.ahead.used);
        while *used + self.bytes > self.ahead.room {
            if matches!(*lock(&self.stage), Stage::Taken) {
                return;
            }
            used = self.ahead.freed.wait(used).unwrap_or_else(PoisonError::into_inner);
        }
        *used += self.bytes;
        drop(used);
        {
            let mut stage = lock(&self.stage);
            if !matches!(*stage, Stage::Asked) {
                drop(stage);
                return self.ahead.free(self.bytes);
            }
            *stage = Stage::Making;
        }
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.make()))
            .unwrap_or_else(|_| Err(anyhow!("{}: frame {} could not be made", self.source.path, self.how.index)));
        *lock(&self.stage) = Stage::Made(got);
        self.made.notify_all();
    }
}

impl Drop for Frame {
    fn drop(&mut self) {
        if matches!(*lock(&self.stage), Stage::Made(_)) {
            self.ahead.free(self.bytes);
        }
    }
}

impl Make for Fitted {
    fn rgb(&self) -> Result<Vec<u8>> {
        let mut stage = lock(&self.0.stage);
        while matches!(*stage, Stage::Making) {
            stage = self.0.made.wait(stage).unwrap_or_else(PoisonError::into_inner);
        }
        let was = std::mem::replace(&mut *stage, Stage::Taken);
        drop(stage);
        match was {
            Stage::Made(got) => {
                self.0.ahead.free(self.0.bytes);
                got
            }
            _ => {
                // a thread may be waiting for room for it
                let used = lock(&self.0.ahead.used);
                self.0.ahead.freed.notify_all();
                drop(used);
                self.0.make()
            }
        }
    }

    fn want(&self) {
        let ahead = &self.0.ahead;
        if self.0.bytes <= ahead.room {
            ahead.asked.send(self.0.clone()).ok();
        }
    }
}

/// The part of a frame of `size` that shows in a picture of `to` (x, y, w, h, as it is shown: mirrored first), the size it
/// is resized to, and where in the picture its corner is.
pub fn placed(size: [u32; 2], to: [u32; 2], how: &Shot) -> ([f64; 4], [u32; 2], [u32; 2]) {
    let ([w, h], [tw, th]) = (size.map(f64::from), to.map(f64::from));
    if how.cover {
        let s = (tw / w).max(th / h);
        let focus = [if how.mirror { 1.0 - how.focus[0] } else { how.focus[0] }, how.focus[1]];
        let side = |to: f64, n: f64| rint(to / s).clamp(1.0, n);
        let (cw, ch) = (side(tw, w), side(th, h));
        let from = |f: f64, n: f64, c: f64| rint((f * n - c / 2.0).max(0.0).min(n - c));
        ([from(focus[0], w, cw), from(focus[1], h, ch), cw, ch], to, [0, 0])
    } else {
        let s = (tw / w).min(th / h);
        let small = [rint(w * s).clamp(1.0, tw) as u32, rint(h * s).clamp(1.0, th) as u32];
        ([0.0, 0.0, w, h], small, [(to[0] - small[0]) / 2, (to[1] - small[1]) / 2])
    }
}

/// A frame of `size` fitted into a picture of `to`: the pixels, their size, and where in the picture their corner is.
pub fn fitted(rgb: &[u8], size: [u32; 2], to: [u32; 2], how: &Shot) -> (Vec<u8>, [u32; 2], [u32; 2]) {
    let (part, small, at) = placed(size, to, how);
    let [x0, y0, cw, ch] = part.map(|v| v as usize);
    let (fw, nw, nh) = (size[0] as usize, small[0] as usize, small[1] as usize);
    let mut cut = Vec::with_capacity(cw * ch * 3);
    for row in rgb.chunks_exact(fw * 3).skip(y0).take(ch) {
        if how.mirror {
            let end = (fw - x0) * 3;
            row[end - cw * 3..end].rchunks_exact(3).for_each(|p| cut.extend_from_slice(p));
        } else {
            cut.extend_from_slice(&row[x0 * 3..(x0 + cw) * 3]);
        }
    }
    if [cw, ch] == [nw, nh] {
        return (cut, small, at);
    }
    let shares = if how.nearest { nearest } else if nw < cw || nh < ch { area } else { cubic };
    let out = resampled(&cut, cw, &shares(nw, cw), &shares(nh, ch));
    (out.into_iter().map(|v| v.round_ties_even().clamp(0.0, 255.0) as u8).collect(), small, at)
}

#[cfg(test)]
mod tests {
    use super::{Shot, fitted};

    #[test]
    fn a_video_fills_the_picture_about_its_focus() {
        // four columns, each its own colour, into a picture half as wide: the two at the focus
        let rgb: Vec<u8> = (0..2).flat_map(|_| (0..4u8).flat_map(|x| [x * 50; 3])).collect();
        let shot = |focus: f64, mirror| Shot { name: "", index: 0, entry: 0, cover: true, focus: [focus, 0.5], mirror, nearest: false };
        let row = |s: &Shot| fitted(&rgb, [4, 2], [2, 2], s).0.as_chunks::<3>().0.iter().take(2).map(|p| p[0]).collect::<Vec<_>>();
        assert_eq!(row(&shot(0.0, false)), [0, 50]);
        assert_eq!(row(&shot(1.0, false)), [100, 150]);
        assert_eq!(row(&shot(0.0, true)), [50, 0]);
    }
}
