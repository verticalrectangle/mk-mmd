//! A clip watched from its first frame to its last: its body, hands, face and camera, stretches of frames side by side.
//! And the clips of a set fetched and watched.

use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, ensure};
use mk_base::np;
use mk_film::finish::clips;
use mk_film::fx::run::Shot;
use mk_film::pintrack::fit::Similarity;
use mk_film::pintrack::image::Grey;
use mkr_post::fx::clip::Source;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::camera::{Ground, moved};
use super::dsp::{median, percentile};
use super::see::face::{self, Face, Faces};
use super::see::hand::{Hand, Hands};
use super::see::pose::{self, Pose};
use super::see::{Mark, Picture, Rect};
use super::store::Set;
use super::track::{BODY, FACE, HAND, SHAPES, Track};
use super::{models, pexels};
use crate::common::round;

/// The face is looked for in a square of this many pixels.
const FACE_SIDE: u32 = 512;
/// How sure a thing found in a clip must be; and in a single picture.
const SURE: f32 = 0.3;
const SURE_ALONE: f32 = 0.5;
/// Frames the head's place is taken from, and threads that look at them.
const PICKS: usize = 24;
const PICKERS: usize = 4;
/// A frame's size when it is only asked whether it is another shot.
const THUMB: [usize; 2] = [64, 36];
/// Frames of a stretch that one thread looks at, and frames before it that tell where things are.
const STRETCH: usize = 32;
const LEAD: usize = 3;

/// All that is asked of a frame.
struct Frame {
    pic: Picture,
    ground: Ground,
    thumb: Vec<f32>,
}

fn picture(s: &Source, i: usize) -> Result<Picture> {
    let [w, h] = s.size.map(|v| v as usize);
    Ok(Picture { w, h, data: clips::rgb(s, i as u32)? })
}

/// A grey picture in another size, each pixel the mean of what it covers.
fn shrunk(g: &Grey, w: usize, h: usize) -> Vec<f32> {
    let shares = |n: usize, m: usize| -> Vec<Vec<(usize, f32)>> {
        let k = m as f64 / n as f64;
        let part = |i: usize| {
            let (a, b) = (i as f64 * k, (i + 1) as f64 * k);
            (a as usize..(b.ceil() as usize).min(m))
                .map(|j| (j, ((b.min((j + 1) as f64) - a.max(j as f64)) / k) as f32))
                .filter(|s| s.1 > 1e-6)
                .collect()
        };
        (0..n).map(part).collect()
    };
    let (across, down) = (shares(w, g.w), shares(h, g.h));
    down.par_iter()
        .flat_map_iter(|rows| {
            let mut out = vec![0.0f32; w];
            for &(y, by) in rows {
                let row = &g.data[y * g.w..][..g.w];
                for (o, cols) in out.iter_mut().zip(&across) {
                    *o += by * cols.iter().map(|&(x, share)| share * row[x] as f32).sum::<f32>();
                }
            }
            out.into_iter().map(|v| v.round_ties_even())
        })
        .collect()
}

/// The square around the head in a clip (left, top, side in pixels), from the body in frames spread over it. None: nobody
/// is found.
pub fn head_square(s: &Source, models: &Path) -> Result<Option<[usize; 3]>> {
    let last = (s.count as f64 - 1.0).max(0.0);
    let mut picks: Vec<usize> = np::linspace(0.0, last, PICKS).into_iter().map(|v| v as usize).collect();
    picks.dedup();
    let (w, h) = (s.size[0] as f64, s.size[1] as f64);
    let (give, take) = sync_channel::<Picture>(PICKERS);
    let take = Arc::new(Mutex::new(take));
    let heads: Vec<[f64; 3]> = thread::scope(|scope| {
        // The last thread to end closes the way in: nobody waits for one that failed.
        let look = |take: Arc<Mutex<Receiver<Picture>>>| -> Result<Vec<[f64; 3]>> {
            let mut pose = Pose::new(models, SURE_ALONE)?;
            let mut out = Vec::new();
            loop {
                let next = take.lock().map_err(|_| anyhow!("a thread beside this one failed"))?.recv();
                let Ok(pic) = next else { return Ok(out) };
                out.extend(pose.find(&pic)?.and_then(|b| head(&b, w, h)));
            }
        };
        let all: Vec<_> = (0..PICKERS)
            .map(|_| {
                let take = take.clone();
                scope.spawn(move || look(take))
            })
            .collect();
        drop(take);
        for i in picks {
            if give.send(picture(s, i)?).is_err() {
                break;
            }
        }
        drop(give);
        let mut heads = Vec::new();
        for t in all {
            heads.extend(joined(t)?);
        }
        anyhow::Ok(heads)
    })?;
    if heads.len() < 6 {
        return Ok(None);
    }
    let of = |k: usize| heads.iter().map(|v| v[k]).collect::<Vec<f64>>();
    let width = median(&of(2));
    let ends = [of(0), of(1)].map(|v| (percentile(&v, 5.0), percentile(&v, 95.0)));
    let way = ends.iter().map(|(a, b)| b - a).fold(0.0, f64::max);
    let side = (2.8 * width).max(way + 2.0 * width).max(192.0).min(w.min(h)).floor();
    let from = |(a, b): (f64, f64), full: f64| ((a + b) / 2.0 - side / 2.0).clamp(0.0, full - side) as usize;
    Ok(Some([from(ends[0], w), from(ends[1], h), side as usize]))
}

/// The middle of a body's head and its width, in pixels; None when the head is not in sight.
fn head(b: &[Mark; BODY], w: f64, h: f64) -> Option<[f64; 3]> {
    let at = |i: usize| [b[i].x as f64 * w, b[i].y as f64 * h];
    let mean = |f: &dyn Fn(usize) -> f64| (0..9).map(f).sum::<f64>() / 9.0;
    let apart = |i: usize, j: usize| (at(i)[0] - at(j)[0]).hypot(at(i)[1] - at(j)[1]);
    if mean(&|i| b[i].seen as f64) < 0.5 {
        return None;
    }
    // By the shoulders where they are in sight, else by the eyes' outer corners.
    let wide = if b[11].seen > 0.5 && b[12].seen > 0.5 { apart(11, 12) / 2.6 } else { apart(3, 6) * 1.7 };
    Some([mean(&|i| at(i)[0]), mean(&|i| at(i)[1]), wide])
}

fn joined<T>(t: thread::ScopedJoinHandle<'_, Result<T>>) -> Result<T> {
    t.join().map_err(|_| anyhow!("a tracking thread failed"))?
}

/// What finds a thing in a picture, starting from where it was in the last one.
trait Eye: Send {
    /// Where it will be in the next picture; the default: not known, look everywhere.
    type Next: Clone + Default + Send;
    type Found: Send;

    fn next(&mut self) -> &mut Self::Next;
    fn see(&mut self, pic: &Picture) -> Result<Self::Found>;
    /// Whether from here on both find the same.
    fn same(a: &Self::Next, b: &Self::Next) -> bool;
}

/// Two boxes that lie on each other but for a few hundredths.
fn on(a: &Rect, b: &Rect) -> bool {
    a.overlap(b) > 0.95
}

impl Eye for Pose {
    type Next = Option<Rect>;
    type Found = Option<([Mark; BODY], f32)>;

    fn next(&mut self) -> &mut Self::Next {
        &mut self.next
    }

    fn see(&mut self, pic: &Picture) -> Result<Self::Found> {
        self.follow(pic)
    }

    fn same(a: &Self::Next, b: &Self::Next) -> bool {
        a.as_ref().zip(b.as_ref()).map_or(a.is_none() == b.is_none(), |(a, b)| on(a, b))
    }
}

impl Eye for Faces {
    type Next = Option<Rect>;
    type Found = Option<face::Found>;

    fn next(&mut self) -> &mut Self::Next {
        &mut self.next
    }

    fn see(&mut self, pic: &Picture) -> Result<Self::Found> {
        self.follow(pic)
    }

    fn same(a: &Self::Next, b: &Self::Next) -> bool {
        Pose::same(a, b)
    }
}

impl Eye for Hands {
    type Next = Vec<Rect>;
    type Found = Vec<Hand>;

    fn next(&mut self) -> &mut Self::Next {
        &mut self.next
    }

    fn see(&mut self, pic: &Picture) -> Result<Self::Found> {
        self.follow(pic)
    }

    fn same(a: &Self::Next, b: &Self::Next) -> bool {
        a.len() == b.len() && a.iter().all(|a| b.iter().any(|b| on(a, b)))
    }
}

/// Eyes of one kind, as many as look at once.
struct Eyes<E: Eye> {
    make: Box<dyn Fn() -> Result<E> + Sync + Send>,
    idle: Mutex<Vec<E>>,
    /// Where the clip was left.
    left: E::Next,
}

impl<E: Eye> Eyes<E> {
    fn new(make: impl Fn() -> Result<E> + Sync + Send + 'static) -> Eyes<E> {
        Eyes { make: Box::new(make), idle: Mutex::new(Vec::new()), left: E::Next::default() }
    }

    fn with<R>(&self, work: impl FnOnce(&mut E) -> Result<R>) -> Result<R> {
        let idle = self.idle.lock().map_err(|_| anyhow!("a thread beside this one failed"))?.pop();
        let mut eye = idle.map_or_else(|| (self.make)(), Ok)?;
        let out = work(&mut eye)?;
        self.idle.lock().map_err(|_| anyhow!("a thread beside this one failed"))?.push(eye);
        Ok(out)
    }

    /// What is found in the clip's next `n` pictures. Stretches of them are looked at side by side, each from a few pictures
    /// before it; where a stretch begins otherwise than the one before it ends, it is looked at again from there until the
    /// two agree: what comes out is what one eye finds from the first picture to the last.
    fn follow<'p>(&mut self, n: usize, pic: impl Fn(usize) -> Cow<'p, Picture> + Sync) -> Result<Vec<E::Found>>
    where
        E::Next: Sync,
    {
        let mut all: Vec<(E::Found, E::Next)> = (0..n.div_ceil(STRETCH))
            .into_par_iter()
            .map(|k| {
                let from = k * STRETCH;
                self.with(|eye| {
                    *eye.next() = if k == 0 { self.left.clone() } else { E::Next::default() };
                    for i in if k == 0 { 0..0 } else { from - LEAD..from } {
                        eye.see(&pic(i))?;
                    }
                    (from..(from + STRETCH).min(n)).map(|i| Ok((eye.see(&pic(i))?, eye.next().clone()))).collect::<Result<Vec<_>>>()
                })
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten()
            .collect();
        for from in (STRETCH..n).step_by(STRETCH) {
            self.with(|eye| {
                *eye.next() = all[from - 1].1.clone();
                for (i, one) in all.iter_mut().enumerate().skip(from) {
                    let found = eye.see(&pic(i))?;
                    let agreed = E::same(eye.next(), &one.1);
                    if agreed {
                        break;
                    }
                    *one = (found, eye.next().clone());
                }
                Ok(())
            })?;
        }
        if let Some(last) = all.last() {
            self.left = last.1.clone();
        }
        Ok(all.into_iter().map(|v| v.0).collect())
    }
}

/// Follows everything in the first `most` seconds of a clip. `say` hears how many frames are done, and of how many.
pub fn watch(path: &Path, models: &Path, most: f64, say: impl Fn(usize, usize)) -> Result<Track> {
    let clip = clips::open(path, None)?;
    let s = &clip.opencv;
    let fps = if (1.0..=240.0).contains(&s.fps) { s.fps } else { 30.0 };
    let n = (s.count as usize).min((most * fps) as usize);
    ensure!(n >= 2, "no frames could be decoded from {}", path.display());
    let size = s.size.map(|v| v as usize);
    let [w, h] = size;
    let roi = head_square(s, models)?;
    // Whole milliseconds, as the networks were taught to expect.
    let time = |i: usize| np::rint(i as f64 * 1000.0 / fps) as i64 * 1000;
    let [a, b, c] = [models.to_path_buf(), models.to_path_buf(), models.to_path_buf()];
    let mut bodies = Eyes::new(move || Pose::new(&a, SURE));
    let mut palms = Eyes::new(move || Hands::new(&b, SURE));
    let mut heads = Eyes::new(move || Faces::new(&c, SURE));
    let (mut body_steady, mut face_steady) = (pose::Steady::default(), face::Steady::new(models)?);
    let mut t = Track { fps, w: w as f64, h: h as f64, n, roi, ..Track::default() };
    let mut gone = Similarity::NONE;
    let mut last: Option<Frame> = None;

    // As many frames at once as fit a few hundred megabytes, in whole stretches.
    let block = (400_000_000 / (w * h * 3)).clamp(2 * STRETCH, 8 * STRETCH) / STRETCH * STRETCH;
    thread::scope(|scope| {
        let (give, take) = sync_channel::<Result<Vec<Frame>>>(1);
        scope.spawn(move || {
            for from in (0..n).step_by(block) {
                if give.send(frames(s, from..(from + block).min(n))).is_err() {
                    return;
                }
            }
        });
        for frames in take {
            let mut frames = frames?;
            let (k, done) = (frames.len(), t.cam.len());
            let whole = |i: usize| Cow::Borrowed(&frames[i].pic);
            let square = |i: usize| match roi {
                Some([x, y, side]) => Cow::Owned(enlarged(&frames[i].pic, x, y, side)),
                None => whole(i),
            };
            let (body, (hands, face)) = rayon::join(|| bodies.follow(k, whole), || rayon::join(|| palms.follow(k, whole), || heads.follow(k, square)));
            for (i, b) in body?.into_iter().enumerate() {
                let b = body_steady.next(b, size, time(done + i));
                t.body.extend(b.map_or([[f32::NAN; 4]; BODY], |b| b.map(|m| [m.x, m.y, m.z, m.seen])));
            }
            for found in hands? {
                t.hands.extend(found.iter().flatten().map(|m| [m.x, m.y, m.z]));
                t.hands.resize(t.hands.len() + (2 - found.len()) * HAND, [f32::NAN; 3]);
            }
            let seen = if roi.is_some() { [FACE_SIDE as usize; 2] } else { size };
            for (i, f) in face?.into_iter().enumerate() {
                put(&mut t, face_steady.next(f, seen, time(done + i)));
            }
            let moves: Vec<_> = (0..k)
                .into_par_iter()
                .map(|i| {
                    let before = if i == 0 { last.as_ref()? } else { &frames[i - 1] };
                    let changed = before.thumb.iter().zip(&frames[i].thumb).map(|(a, b)| (a - b).abs()).sum::<f32>();
                    let body = &t.body[(done + i - 1) * BODY..][..BODY];
                    Some((moved(&before.ground, &frames[i].ground, body), changed / before.thumb.len() as f32))
                })
                .collect();
            let middle = [w as f64 / 2.0, h as f64 / 2.0];
            for one in moves {
                let (way, changed) = one.unwrap_or((None, f32::NAN));
                if let Some((s, _)) = way {
                    gone = s.after(&gone);
                }
                let at = gone.at(middle);
                t.cam.push([(at[0] - middle[0]) as f32, (at[1] - middle[1]) as f32]);
                t.cam_inl.push(way.map_or(f32::NAN, |w| w.1 as f32));
                t.fdiff.push(changed);
            }
            last = frames.pop();
            say(t.cam.len(), n);
        }
        anyhow::Ok(())
    })?;
    Ok(t)
}

/// Frames of a clip, ready to be looked at.
fn frames(s: &Source, which: Range<usize>) -> Result<Vec<Frame>> {
    let all: Vec<Picture> = which.map(|i| picture(s, i)).collect::<Result<_>>()?;
    let one = |pic: Picture| {
        let grey = Grey::of(&pic.data, pic.w);
        Frame { thumb: shrunk(&grey, THUMB[0], THUMB[1]), ground: Ground::of(grey.shrunk(0.5)), pic }
    };
    Ok(all.into_par_iter().map(one).collect())
}

/// A frame's face added to a track, from the square it was looked for in to the frame.
fn put(t: &mut Track, found: Option<Face>) {
    let Some(f) = found else {
        t.face.resize(t.face.len() + FACE, [f32::NAN; 3]);
        t.shapes.resize(t.shapes.len() + SHAPES, f32::NAN);
        t.head.push([f32::NAN; 16]);
        return;
    };
    let (w, h) = (t.w as f32, t.h as f32);
    t.face.extend(f.marks.iter().map(|m| match t.roi.map(|r| r.map(|v| v as f32)) {
        Some([x, y, side]) => [(x + m.x * side) / w, (y + m.y * side) / h, m.z * side / w],
        None => [m.x, m.y, m.z],
    }));
    t.shapes.extend(f.shapes);
    t.head.push(f.head);
}

/// The square of a picture the face is looked for in, in the size it is looked for.
fn enlarged(pic: &Picture, x: usize, y: usize, side: usize) -> Picture {
    let rows = pic.data.chunks_exact(pic.w * 3).skip(y).take(side);
    let cut: Vec<u8> = rows.flat_map(|r| &r[x * 3..(x + side) * 3]).copied().collect();
    let how = Shot { name: "", index: 0, entry: 0, cover: true, focus: [0.5; 2], mirror: false, nearest: false };
    let (data, [w, h], _) = clips::fitted(&cut, [side as u32; 2], [FACE_SIDE; 2], &how);
    Picture { w: w as usize, h: h as usize, data }
}

// ---------------------------------------------------------------------------------------------------- the set
/// How the clips of a set are watched.
pub struct Ask {
    /// Clips at once: one keeps the whole processor busy.
    pub jobs: usize,
    /// The smallest short side of the file that is fetched, in pixels.
    pub min_height: u32,
    /// Seconds of a clip.
    pub most: f64,
    /// Clips with a track too.
    pub force: bool,
}

/// Fetches and watches every clip of a set that has no track yet; what was done.
pub fn track_set(set: &Set, ask: &Ask) -> Result<Value> {
    let clips = set.need_clips()?;
    let id = |c: &Value| c["id"].as_i64().unwrap_or_default();
    let (todo, done): (Vec<&Value>, Vec<&Value>) = clips.iter().partition(|c| ask.force || !set.track(id(c)).exists());
    let (mut tracked, mut failed) = (Vec::new(), Vec::new());
    if !todo.is_empty() {
        let models = models::ensure()?;
        let mut work = Vec::new();
        for c in todo {
            match pexels::fetch_clip(set, c, ask.min_height) {
                Ok(what) => work.push((id(c), what)),
                Err(e) => failed.push(json!({"id": c["id"], "error": format!("{e:#}")})),
            }
        }
        let jobs = ask.jobs.clamp(1, work.len().max(1));
        if !work.is_empty() {
            eprintln!("  tracking {} clip(s), {jobs} at once", work.len());
        }
        let next = Mutex::new(work.into_iter());
        let (give, take): (SyncSender<(i64, Result<Value>)>, _) = sync_channel(jobs);
        thread::scope(|scope| {
            for _ in 0..jobs {
                let (give, next, models) = (give.clone(), &next, &models);
                scope.spawn(move || {
                    while let Some((id, what)) = next.lock().ok().and_then(|mut w| w.next()) {
                        let one = track_clip(set, id, models, ask.most).map(|mut r| {
                            r["rendition"] = json!(what);
                            r
                        });
                        if give.send((id, one)).is_err() {
                            return;
                        }
                    }
                });
            }
            drop(give);
            for (id, one) in take {
                match one {
                    Ok(r) => {
                        eprintln!("  tracked {id}: {} frames in {} s", r["frames"], r["track_seconds"]);
                        tracked.push(r);
                    }
                    Err(e) => failed.push(json!({"id": id, "error": format!("{e:#}")})),
                }
            }
        });
    }
    tracked.sort_by_key(|r| r["id"].as_i64());
    let skipped: Vec<_> = done.iter().map(|c| &c["id"]).collect();
    Ok(json!({"set": set.name, "tracked": tracked, "skipped": skipped, "failed": failed}))
}

fn track_clip(set: &Set, id: i64, models: &Path, most: f64) -> Result<Value> {
    let begun = Instant::now();
    let t = watch(&set.video(id), models, most, |i, n| eprintln!("  clip {id}: {i} of {n} frames, {:.0} s", begun.elapsed().as_secs_f64()))
        .with_context(|| format!("clip {id}"))?;
    let to = set.track(id);
    crate::common::make_room(&to)?;
    t.write(&to)?;
    let whole = clips::open(&set.video(id), None)?.source.count as usize;
    Ok(json!({
        "id": id, "frames": t.n, "seconds": round(t.n as f64 / t.fps, 2), "truncated": whole > t.n, "fps": t.fps,
        "size": [t.w as u32, t.h as u32], "head_roi": t.roi, "track_seconds": round(begun.elapsed().as_secs_f64(), 1),
        "track_bytes": std::fs::metadata(&to)?.len(),
    }))
}
