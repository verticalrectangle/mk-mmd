//! What stays of the video a run before wrote: the finished frames kept as they were encoded, in the video itself. Each
//! group of pictures (GROUP frames from one IDR frame to the next) is known by a digest of everything its frames are made
//! from; a group whose digest is the one written down with the video is taken from the file as it is, and only the others
//! are drawn, finished and encoded. A constant quantiser makes a group the same bytes whatever is around it.

use std::collections::{HashMap};
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use mkr_post::fx::Op;
use mkr_post::job::Job;

use super::shelf;

/// Frames from one IDR frame to the next (the encoder's own default, asked for all the same).
pub const GROUP: usize = 120;

/// The post job's `keep`.
#[derive(Deserialize)]
pub struct Keep {
    /// The file the digests of the video there are written down in.
    pub state: PathBuf,
    /// Files the jobs name in this folder are this run's own: known by what they hold, not by name.
    pub scratch: PathBuf,
    /// {Blender frame: what the frame and its layers are drawn from} (reuse's keys); a frame without one is
    /// always drawn.
    pub keys: HashMap<String, String>,
    /// ffmpeg's arguments to encode frames on its stdin into `{out}`, an MP4 of the picture alone.
    pub segment: Vec<String>,
    /// ffmpeg's arguments to put such an MP4 on its stdin and the sound together into `{out}`.
    pub join: Vec<String>,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct State {
    /// The video's length and time (ns): another file is not the one these digests are of.
    video: (u64, u128),
    frames: usize,
    groups: Vec<Option<String>>,
}

fn stamp(path: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(path).ok()?;
    let t = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some((m.len(), t.as_nanos()))
}

/// Whether an op draws a frame from its own inputs alone (and the pictures it says are held: `Notes::add`). Any other
/// keeps something from the frames before (a mosh's picture, a film's print) and is known by them too; so is one that
/// smears a sky.
fn alone(op: &Op) -> bool {
    use Op::*;
    matches!(op, Warp(_) | Echo(_) | Slitscan(_) | Lens(_) | Shock(_) | Push(_) | Slab(_) | Split(_) | Melt(_) | Flood(_)
        | Spiral(_) | Kaleido(_) | Liquid(_) | Tunnel(_) | Mandala(_) | Trails(_) | Scope(_) | Grid(_) | Stack(_)
        | Pixelsort(_) | Doodle(_) | Tint(_) | Halftone(_) | Invert(_) | Inks(_) | Camcorder(_) | Shapes(_) | Key(_)
        | Rect(_) | Star(_) | Mist(_) | Sheet(_) | Fuse(_) | Ruled(_) | Turn(_) | Tube(_) | Contours(_) | Footage(_)
        | Quad(_) | Columns(_) | Hold(_) | Page(_) | Craft(_))
}

/// A job as what it says is compared and hashed: its `Debug` text, which has every field, and every float exactly.
struct Known {
    text: String,
    /// Whether its picture depends on what the frame before left.
    carried: bool,
    /// The jobs before it that keep a picture this one shows.
    held: Vec<usize>,
    /// What the run's own files it names hold, in the text's order (none: not there).
    own: Vec<Option<blake3::Hash>>,
}

/// A video's jobs as they are known, noted as they come: many of the files they name are gone once read.
pub struct Notes {
    scratch: PathBuf,
    jobs: Vec<Known>,
    /// The jobs that keep a picture, by its key: the last that did.
    keeps: HashMap<String, usize>,
    files: HashMap<String, ((u64, u128), blake3::Hash)>,
}

/// The strings `text` (a `Debug` text) has right after `name`, as they are written there.
fn after<'t>(text: &'t str, name: &str) -> impl Iterator<Item = &'t str> {
    text.match_indices(name).map(move |(i, _)| literal(&text[i + name.len()..]))
}

/// The string literal `text` goes on with (its quote is just before), as it is written.
fn literal(text: &str) -> &str {
    let mut escaped = false;
    let end = text.find(|c| {
        let end = c == '"' && !escaped;
        escaped = c == '\\' && !escaped;
        end
    });
    &text[..end.unwrap_or(text.len())]
}

/// The files a job's text names, as they are written there.
fn named(text: &str) -> impl Iterator<Item = &str> {
    after(text, "\"").filter(|f| f.starts_with('/'))
}

impl Notes {
    pub fn new(keep: &Keep) -> Notes {
        Notes { scratch: keep.scratch.clone(), jobs: Vec::new(), keeps: HashMap::new(), files: HashMap::new() }
    }

    /// The next job, before it is read. One that shows a held picture no job kept is carried from the first frame on.
    pub fn add(&mut self, job: &Job) {
        let text = format!("{job:?}");
        let mut known = Known { carried: !job.ops.iter().all(alone) || text.contains("smear: Some("), held: Vec::new(),
                                own: Vec::new(), text: String::new() };
        for key in after(&text, "held: Some(\"") {
            match self.keeps.get(key) {
                Some(&at) => known.held.push(at),
                None => known.carried = true,
            }
        }
        for key in after(&text, "Hold { key: \"").chain(after(&text, "kept: Some(\"")) {
            self.keeps.insert(key.to_string(), self.jobs.len());
        }
        for f in named(&text).filter(|f| Path::new(f).starts_with(&self.scratch)) {
            let now = stamp(Path::new(f));
            known.own.push(match (self.files.get(f), now) {
                (Some((was, hash)), Some(now)) if *was == now => Some(*hash),
                (_, Some(now)) => std::fs::read(f).ok().map(|b| {
                    let hash = blake3::hash(&b);
                    self.files.insert(f.to_string(), (now, hash));
                    hash
                }),
                (_, None) => None,
            });
        }
        known.text = text;
        self.jobs.push(known);
    }

    /// Each job's digest: its text, the keys of the frames whose pictures it reads, what the other files it names hold,
    /// the digests of the jobs whose pictures it shows or carries on; why it has none otherwise.
    fn digests(&self, base: &[u8], keep: &Keep, pictures: Option<&Path>) -> Vec<Result<blake3::Hash>> {
        let mut all: Vec<Result<blake3::Hash>> = Vec::with_capacity(self.jobs.len());
        for (k, job) in self.jobs.iter().enumerate() {
            let of = |at: usize| all[at].as_ref().map_err(|_| anyhow!("a frame it goes on from is not known"));
            let got = (|| {
                let mut h = blake3::Hasher::new();
                h.update(base);
                let mut text = std::borrow::Cow::Borrowed(job.text.as_str());
                let mut own = job.own.iter();
                for f in named(&job.text) {
                    if f.contains('\\') {                // written otherwise than it is
                        bail!("a file's name cannot be read: {f}");
                    }
                    let path = Path::new(f);
                    let drawn = pictures.and_then(|d| path.strip_prefix(d).ok()).and_then(Path::to_str).filter(|p| p.ends_with(".png"));
                    if path.starts_with(&self.scratch) {
                        h.update(own.next().copied().flatten().with_context(|| format!("not there: {f}"))?.as_bytes());
                        text = text.replace(f, "").into();
                    } else if let Some(rel) = drawn {
                        let frame = shelf::frame_of(path).with_context(|| format!("no frame's picture: {f}"))?;
                        h.update(keep.keys.get(&frame.to_string()).with_context(|| format!("frame {frame} has no key"))?.as_bytes());
                        text = text.replace(f, rel).into();
                    } else if let Some((len, time)) = stamp(path).filter(|_| path.is_file()) {
                        h.update(&len.to_le_bytes()).update(&time.to_le_bytes());
                    }
                }
                h.update(text.as_bytes());
                for &at in &job.held {
                    h.update(of(at)?.as_bytes());
                }
                if job.carried && k > 0 {
                    h.update(of(k - 1)?.as_bytes());
                }
                Ok(h.finalize())
            })();
            all.push(got);
        }
        all
    }
}

/// The jobs to finish for `fresh` to be right: those, and the ones each carries on or shows a picture of.
fn finished(jobs: &[Known], fresh: &[Range<usize>]) -> Vec<bool> {
    let mut out = vec![false; jobs.len()];
    for r in fresh {
        out[r.clone()].fill(true);
    }
    for k in (0..jobs.len()).rev() {
        if out[k] {
            if jobs[k].carried && k > 0 {
                out[k - 1] = true;
            }
            for &at in &jobs[k].held {
                out[at] = true;
            }
        }
    }
    out
}

/// A run's work, group by group.
pub struct Plan {
    groups: Vec<Option<String>>,
    frames: usize,
    /// The frames to encode, in runs of whole groups.
    pub fresh: Vec<Range<usize>>,
    /// Why some group cannot be known, and so is made anew every time.
    pub unknown: Option<String>,
    /// For each frame, whether it is to be finished: those are, and the ones they carry something on from.
    pub finish: Vec<bool>,
}

impl Plan {
    /// What of `video` stays for `jobs` (all of the clip's, in order), `base` what every frame depends on besides,
    /// `pictures` the folder of those a render draws (known by their frames' keys; none: every picture is a file).
    pub fn new(jobs: &Notes, base: &[u8], keep: &Keep, pictures: Option<&Path>, video: &Path) -> Plan {
        let n = jobs.jobs.len();
        let each = jobs.digests(base, keep, pictures);
        let unknown = each.iter().enumerate().find_map(|(k, d)| Some(format!("clip frame {k}: {:#}", d.as_ref().err()?)));
        let groups: Vec<Option<String>> = each.chunks(GROUP).map(|g| {
            let mut h = blake3::Hasher::new();
            for d in g {
                h.update(d.as_ref().ok()?.as_bytes());
            }
            Some(h.finalize().to_hex().to_string())
        }).collect();
        let was = std::fs::read(&keep.state).ok().and_then(|b| serde_json::from_slice::<State>(&b).ok())
            .filter(|s| s.frames == n && Some(s.video) == stamp(video));
        let stays = |i: usize| was.as_ref().is_some_and(|w| groups[i].is_some() && w.groups.get(i) == Some(&groups[i]));
        let mut fresh: Vec<Range<usize>> = Vec::new();
        for i in (0..groups.len()).filter(|&i| !stays(i)) {
            let r = i * GROUP..((i + 1) * GROUP).min(n);
            match fresh.last_mut() {
                Some(last) if last.end == r.start => last.end = r.end,
                _ => fresh.push(r),
            }
        }
        let finish = finished(&jobs.jobs, &fresh);
        Plan { groups, frames: n, fresh, unknown, finish }
    }

    /// Whether every frame is to be encoded (the video is then written as one).
    pub fn whole(&self) -> bool {
        self.fresh.len() == 1 && self.fresh[0] == (0..self.frames)
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The frames that stay.
    pub fn stay(&self) -> usize {
        self.frames - self.fresh.iter().map(|r| r.len()).sum::<usize>()
    }

    /// Write down what `video` holds now.
    pub fn save(&self, state: &Path, video: &Path) -> Result<()> {
        let s = State { video: stamp(video).with_context(|| format!("{}: not written", video.display()))?,
                        frames: self.frames, groups: self.groups.clone() };
        if let Some(d) = state.parent() {
            std::fs::create_dir_all(d)?;
        }
        std::fs::write(state, serde_json::to_vec(&s)?).with_context(|| format!("cannot write {}", state.display()))
    }
}

/// The video track of an MP4: its H.264 frames as they lie there, and the boxes it is described by.
pub struct Stream {
    file: std::fs::File,
    frames: Vec<(u64, u32)>,
    moov: Vec<u8>,
}

fn be(b: &[u8]) -> u64 {
    b.iter().fold(0, |v, &x| v << 8 | x as u64)
}

/// The boxes of `b`: (their name, what they hold).
fn boxes(b: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let head = b.get(at..at + 8)?;
        let (size, skip) = match be(&head[..4]) {
            0 => ((b.len() - at) as u64, 8),
            1 => (be(b.get(at + 8..at + 16)?), 16),
            s => (s, 8),
        };
        let held = b.get(at + skip..at + size as usize)?;
        at += size as usize;
        Some((&head[4..8], held))
    })
}

fn find<'b>(b: &'b [u8], path: &[&[u8; 4]]) -> Option<&'b [u8]> {
    match path {
        [] => Some(b),
        [first, rest @ ..] => find(boxes(b).find(|(n, _)| n == first)?.1, rest),
    }
}

impl Stream {
    pub fn open(path: &Path) -> Result<Stream> {
        let mut file = std::fs::File::open(path).with_context(|| format!("cannot read {}", path.display()))?;
        let moov = {
            let mut at = 0u64;
            loop {
                let mut head = [0u8; 16];
                file.seek(SeekFrom::Start(at))?;
                file.read_exact(&mut head[..8]).with_context(|| format!("{}: no moov", path.display()))?;
                let (size, skip) = match be(&head[..4]) {
                    1 => {
                        file.read_exact(&mut head[8..])?;
                        (be(&head[8..]), 16)
                    }
                    0 => bail!("{}: no moov", path.display()),
                    s => (s, 8),
                };
                if &head[4..8] == b"moov" {
                    let mut b = vec![0; (size - skip) as usize];
                    file.read_exact(&mut b)?;
                    break b;
                }
                at += size;
            }
        };
        let frames = Stream::video(&moov).and_then(Stream::frames).with_context(|| format!("{}: no H.264 track", path.display()))?;
        Ok(Stream { file, frames, moov })
    }

    /// The video's trak box.
    fn video(moov: &[u8]) -> Option<&[u8]> {
        boxes(moov).find(|(n, t)| *n == b"trak" && Stream::entry(t).is_some()).map(|(_, t)| t)
    }

    /// How its frames are coded: its avc1 entry (after stsd's version and count).
    fn entry(trak: &[u8]) -> Option<&[u8]> {
        let stsd = find(trak, &[b"mdia", b"minf", b"stbl", b"stsd"])?;
        boxes(stsd.get(8..)?).find(|(n, _)| *n == b"avc1").map(|(_, e)| e)
    }

    fn frames(trak: &[u8]) -> Option<Vec<(u64, u32)>> {
        let table = find(trak, &[b"mdia", b"minf", b"stbl"])?;
        let words = |b: &[u8], n: usize| -> Vec<u64> { b.chunks_exact(n).map(be).collect() };
        let stsz = find(table, &[b"stsz"])?;
        let (same, count) = (be(stsz.get(4..8)?) as u32, be(stsz.get(8..12)?) as usize);
        let sizes: Vec<u32> = if same > 0 { vec![same; count] } else { words(stsz.get(12..)?, 4).iter().map(|&v| v as u32).collect() };
        let chunks = match find(table, &[b"stco"]) {
            Some(b) => words(b.get(8..)?, 4),
            None => words(find(table, &[b"co64"])?.get(8..)?, 8),
        };
        let runs = words(find(table, &[b"stsc"])?.get(8..)?, 4);
        let mut frames = Vec::with_capacity(count);
        let mut run = 0;
        for (c, &start) in chunks.iter().enumerate() {
            while runs.get(3 * (run + 1)).is_some_and(|&first| first <= c as u64 + 1) {
                run += 1;
            }
            let mut at = start;
            for _ in 0..*runs.get(3 * run + 1)? {
                let size = *sizes.get(frames.len())?;
                frames.push((at, size));
                at += size as u64;
            }
        }
        (frames.len() == count).then_some(frames)
    }

    pub fn count(&self) -> usize {
        self.frames.len()
    }

    /// The track with each of its frames taken from the stream `from` says, the frame's place in it beside it (their
    /// times stay: they are coded alike), written to `out` as an MP4 that is read from its start on.
    pub fn write(&self, from: &[(&Stream, usize)], out: &mut impl Write) -> Result<()> {
        let trak = Stream::video(&self.moov).context("no video track")?;
        if from.len() != self.count() || from.iter().any(|(s, _)| Stream::video(&s.moov).and_then(Stream::coded) != Stream::coded(trak)) {
            bail!("the parts of the video are not coded alike");
        }
        let mut sizes = [0u32, 0, from.len() as u32].map(u32::to_be_bytes).concat();
        let mut total = 0u64;
        for (s, k) in from {
            sizes.extend(s.frames[*k].1.to_be_bytes());
            total += s.frames[*k].1 as u64;
        }
        let run = [0u32, 1, 1, from.len() as u32, 1].map(u32::to_be_bytes).concat();
        let moov = |start: u64| {
            let table = [boxed(b"stsz", &sizes), boxed(b"stsc", &run),
                         boxed(b"co64", &[&[0, 0, 0, 0, 0, 0, 0, 1][..], &start.to_be_bytes()].concat())].concat();
            let head = boxes(&self.moov).find(|(n, _)| *n == b"mvhd").map_or(&[][..], |(_, b)| b);
            boxed(b"moov", &[boxed(b"mvhd", head), boxed(b"trak", &retabled(trak, &table))].concat())
        };
        let kind = boxed(b"ftyp", b"isom\0\0\x02\0isomiso2avc1mp41");
        let start = (kind.len() + moov(0).len() + 16) as u64;
        out.write_all(&kind)?;
        out.write_all(&moov(start))?;
        out.write_all(&[&1u32.to_be_bytes()[..], b"mdat", &(total + 16).to_be_bytes()].concat())?;
        let mut buf = Vec::new();
        for (s, k) in from {
            let (at, size) = s.frames[*k];
            buf.resize(size as usize, 0);
            s.file.read_exact_at(&mut buf, at)?;
            out.write_all(&buf)?;
        }
        Ok(())
    }

    /// What its frames need to be read: the picture's size and the parameter sets.
    fn coded(trak: &[u8]) -> Option<(&[u8], &[u8])> {
        let entry = Stream::entry(trak)?;
        Some((entry.get(24..28)?, find(entry.get(78..)?, &[b"avcC"])?))
    }
}

fn boxed(name: &[u8; 4], held: &[u8]) -> Vec<u8> {
    [&(held.len() as u32 + 8).to_be_bytes()[..], name, held].concat()
}

/// The box `held` (a trak, or one inside it) with `table` for where its samples lie.
fn retabled(held: &[u8], table: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for (name, b) in boxes(held) {
        match name {
            b"mdia" | b"minf" => out.extend(boxed(name.try_into().unwrap(), &retabled(b, table))),
            b"stbl" => out.extend(boxed(b"stbl", &[&retabled(b, table), table].concat())),
            b"stsz" | b"stsc" | b"stco" | b"co64" => {}
            _ => out.extend(boxed(name.try_into().unwrap(), b)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn keep(keys: &[(&str, &str)]) -> Keep {
        Keep { state: "/none".into(), scratch: "/scratch".into(), segment: vec![], join: vec![],
               keys: keys.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect() }
    }

    fn jobs(v: Value) -> Notes {
        let mut notes = Notes::new(&keep(&[]));
        Vec::<Job>::deserialize(v).unwrap().iter().for_each(|j| notes.add(j));
        notes
    }

    fn digests(jobs: &Notes, keys: &[(&str, &str)]) -> Vec<Option<blake3::Hash>> {
        jobs.digests(b"", &keep(keys), Some(Path::new("/r"))).into_iter().map(|d| d.ok()).collect()
    }

    #[test]
    fn a_frame_is_known_by_the_pictures_it_reads() {
        let two = |back: &str| jobs(json!([{"k": 0, "png": "/r/00001.png"}, {"k": 1, "png": "/r/00002.png", "layer": back}]));
        let of = |back, keys: &[(&str, &str)]| digests(&two(back), keys);
        let a = of("/r/00001.png", &[("1", "x"), ("2", "y")]);
        let b = of("/r/00001.png", &[("1", "z"), ("2", "y")]);
        assert!(a[0] != b[0] && a[1] != b[1], "both show frame 1");
        let c = of("/r/00002.png", &[("1", "z"), ("2", "y")]);
        let d = of("/r/00002.png", &[("1", "x"), ("2", "y")]);
        assert!(c[0] != d[0] && c[1] == d[1]);
        assert_eq!(of("/r/00003.png", &[("1", "x"), ("2", "y")])[1], None, "a picture nobody vouches for");
    }

    #[test]
    fn what_a_frame_shows_of_others_is_finished_too() {
        let hold = json!({"op": "hold", "key": "melt.0", "frame": 1});
        let melt = json!({"op": "columns", "held": "melt.0", "width": 4, "offsets": []});
        let all = jobs(json!([{"k": 0}, {"k": 1, "ops": [hold]}, {"k": 2}, {"k": 3, "ops": [melt]}, {"k": 4}]));
        #[allow(clippy::single_range_in_vec_init)]
        let (melted, after) = ([3..4], [4..5]);
        assert_eq!(finished(&all.jobs, &melted), [false, true, false, true, false]);
        assert_eq!(finished(&all.jobs, &after), [false, false, false, false, true]);
        let none = jobs(json!([{"k": 0, "png": "/r/00001.png"}, {"k": 1, "png": "/r/00002.png", "ops": [melt]}]));
        let of = |k| digests(&none, &[("1", k), ("2", "y")]);
        assert!(of("x")[1] != of("z")[1], "a held picture no job here keeps: all before it counts");
    }
}
