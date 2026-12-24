//! Where the pictures, layers and files of an output's frames are, for the effects planned on them ([`Reads`]): the
//! render's folder (`<frame>.png`, `plate/`, `bare/`, `figure/`, `point/`), the project's files, its videos and stems,
//! and a scratch folder for the numbers handed to mkr-post.

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use mk_base::project::Project;
use mk_base::text::outline::{Font, at_axes, spelled};
use mkr_post::fx::{Input, Op};
use mkr_post::fx::footage;
use mkr_post::pngio;
use serde::Deserialize;

use super::{Eye, Outside, Song, Wanted, clips, motion};
use crate::cut::CutPlan;
use crate::cut::portal::Sprite as Ref;
use crate::fx::tiles::Sprite;
use crate::fx::run::{Clip, Cover, Motion, ONCE, Pixels, Reads, Seen, Shot, Stem, missing};
use crate::render::post;

/// A render under way in this process.
pub struct Coming {
    /// The files it makes, one after another.
    pub files: HashSet<PathBuf>,
    /// None comes any more.
    pub stopped: Arc<AtomicBool>,
}

/// One output's frames and what lies beside them.
pub struct Folder<'a> {
    pub proj: &'a Project,
    pub cut: &'a CutPlan,
    pub output: &'a str,
    pub size: [u32; 2],
    /// The render's folder of the output.
    pub dir: PathBuf,
    /// The frames of the cut that are there (or will be: `coming`).
    pub frames: BTreeSet<i64>,
    pub coming: Option<Coming>,
    /// The first frame of the run: what an effect carries from frame to frame starts there.
    pub first: i64,
    outside: &'a dyn Outside,
    scratch: PathBuf,
    songs: HashMap<(String, String), Song>,
    /// The render node that decodes videos.
    card: Option<String>,
    made: AtomicUsize,
    /// What the numbers in the scratch folder may take, and the large ones written there, each with its bytes.
    room: u64,
    written: Mutex<Vec<(PathBuf, u64)>>,
    ahead: Arc<clips::Ahead>,
    slots: Mutex<Vec<String>>,
    clips: Mutex<HashMap<String, Arc<Clip>>>,
    /// The pictures of each sprite source, by its text.
    sprites: Mutex<HashMap<String, Vec<Arc<Sprite>>>>,
    #[allow(clippy::type_complexity)]
    motions: Mutex<HashMap<(i64, u64), Arc<(PathBuf, motion::Measure)>>>,
}

/// What the lock guards is whole between any two statements, so a thread that stopped with it held left nothing half made.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Deserialize)]
struct Point {
    p: [f64; 2],
    #[serde(default)]
    depth: f64,
    m: f64,
}

/// What an output's folder is made for.
pub struct Of<'a> {
    pub proj: &'a Project,
    pub cut: &'a CutPlan,
    pub output: &'a str,
    pub size: [u32; 2],
    pub dir: PathBuf,
    pub frames: BTreeSet<i64>,
    pub coming: Option<Coming>,
    pub outside: &'a dyn Outside,
    /// A folder of this run's own, for the numbers handed to mkr-post, in memory; DISK in it, where it is there, one on
    /// the disk.
    pub scratch: PathBuf,
    /// What those numbers may take of the memory (bytes).
    pub room: u64,
}

/// The folder in a scratch folder that is on the disk.
pub const DISK: &str = "disk";
/// Numbers of no more bytes are not counted.
const SMALL: u64 = 64 << 10;

impl<'a> Folder<'a> {
    /// The folder, its songs' stems read: a missing one is said before anything is drawn.
    pub fn new(of: Of<'a>) -> Result<Folder<'a>> {
        let Of { proj, cut, output, size, dir, frames, coming, outside, scratch, room } = of;
        let mut songs = HashMap::new();
        // named by the entry itself (a scope), or by what it follows (a key)
        let own = cut.fx.iter().flat_map(|fx| fx.all()).map(|fx| (fx, &*fx.map));
        let followed = cut.fx.iter().flat_map(|fx| fx.all()).filter_map(|fx| Some((fx, fx.map.get("follow")?.as_object()?)));
        for (fx, table) in own.chain(followed) {
            let word = |k: &str| table.get(k).and_then(|v| v.as_str());
            let (Some(timeline), Some(stem)) = (word("timeline"), word("stem")) else { continue };
            let key = (timeline.to_owned(), stem.to_owned());
            if let Entry::Vacant(at) = songs.entry(key) {
                at.insert(outside.stem(proj, timeline, stem).with_context(|| fx.what())?);
            }
        }
        let card = mk_base::config::load()?.vaapi_device;
        let card = Path::new(&card).exists().then_some(card);
        let first = frames.first().copied().unwrap_or(proj.frame0);
        Ok(Folder {
            first,
            proj, cut, output, size, dir, frames, coming, outside, scratch, songs, card,
            made: AtomicUsize::new(0),
            room,
            written: Mutex::default(),
            ahead: clips::Ahead::new(room),
            slots: Mutex::default(),
            clips: Mutex::default(),
            sprites: Mutex::default(),
            motions: Mutex::default(),
        })
    }

    pub fn picture(&self, g: i64) -> PathBuf {
        self.dir.join(format!("{g:05}.png"))
    }

    fn layer(&self, kind: &str, key: &str, g: i64) -> PathBuf {
        self.dir.join(format!("{kind}/{key}/{g:05}.png"))
    }

    /// Whether the file is there; while its render is under way, once it is or never comes.
    fn there(&self, path: &Path) -> bool {
        let Some(coming) = self.coming.as_ref().filter(|c| c.files.contains(path)) else { return path.is_file() };
        loop {
            // asked before the file: one that came just before the stop is seen
            let over = coming.stopped.load(Ordering::Acquire);
            if path.is_file() {
                return true;
            }
            if over {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Whether the file is there or is to come.
    pub fn has(&self, path: &Path) -> bool {
        match &self.coming {
            Some(c) => c.files.contains(path),
            None => path.is_file(),
        }
    }

    /// The pictures and layers still to come of `frames`.
    pub fn of_frames(&self, frames: &[i64]) -> Vec<PathBuf> {
        let of = |p: &&PathBuf| p.file_stem().and_then(|s| s.to_str()?.parse().ok()).is_some_and(|f: i64| frames.contains(&f));
        self.coming.iter().flat_map(|c| &c.files).filter(of).cloned().collect()
    }

    /// A layer by its path. One that is still to come is named all the same: whoever reads it waits.
    fn named(&self, path: PathBuf) -> Result<String> {
        if !self.has(&path) {
            return Err(missing(format!("{}: layer missing (mk render makes it)", path.display())));
        }
        Ok(path.to_string_lossy().into_owned())
    }

    fn fresh(&self, what: &str) -> String {
        format!("{what}-{}", self.made.fetch_add(1, Ordering::Relaxed))
    }

    /// The bytes of the cut's picture on frame `g`, RGB.
    fn rgb(&self, path: &Path) -> Result<Vec<u8>> {
        if !self.there(path) {
            return Err(missing(format!("{}: not rendered", path.display())));
        }
        let [w, h] = self.size;
        let packed = pngio::read(path, w, h, pngio::Kind::Picture)?;
        Ok(packed.into_iter().flat_map(|p| { let [r, g, b, _] = p.to_le_bytes(); [r, g, b] }).collect())
    }

    fn point_at(&self, key: &str, g: i64) -> Result<Seen> {
        let path = self.dir.join(format!("point/{key}/{g:05}.json"));
        let read = || -> Option<Point> { serde_json::from_slice(&std::fs::read(&path).ok()?).ok() };
        let got = self.there(&path).then(read).flatten();
        let p = got.ok_or_else(|| missing(format!("{}: layer missing, unreadable or from before its scale was stored \
                                                   (mk render makes it)", path.display())))?;
        Ok(Seen { p: p.p, depth: p.depth, m: p.m })
    }

    fn video(&self, name: &str) -> Result<Arc<Clip>> {
        if let Some(c) = lock(&self.clips).get(name) {
            return Ok(c.clone());
        }
        let said = name.trim();
        if said.is_empty() {
            bail!("clip: empty (a video file or an asset slug)");
        }
        let path = if clips::is_file(said) {
            let p = self.proj.path(said);
            if !p.is_file() {
                bail!("clip '{said}': {} does not exist", p.display());
            }
            p
        } else {
            self.outside.asset(Wanted::Video, Some(said))?
        };
        let clip = Arc::new(clips::open(&path, self.card.as_deref())?);
        Ok(lock(&self.clips).entry(name.to_owned()).or_insert(clip).clone())
    }

    /// The file of a font: a file of the project, or an asset; None: the first asset tagged `mono`. A variable font's axes
    /// stay behind it.
    pub fn font_file(&self, name: Option<&str>) -> Result<PathBuf> {
        let (name, axes) = name.map(spelled).unzip();
        let file = name.filter(|n| {
            let ending = Path::new(n).extension().unwrap_or_default().to_string_lossy().to_lowercase();
            n.contains(['/', '\\', '~']) || ["ttf", "otf", "ttc", "otc"].contains(&ending.as_str())
        });
        let file = match file {
            Some(f) => {
                let p = self.proj.path(f);
                if !p.is_file() {
                    bail!("font '{f}': {} is not a file", p.display());
                }
                p
            }
            None => self.outside.asset(Wanted::Font, name)?,
        };
        Ok(at_axes(file, axes.unwrap_or_default()))
    }

    /// Numbers written for mkr-post in a file `name` of the scratch folder, whole or not at all (another thread may be
    /// asking for the same); where. In its DISK once the folder, which is in memory, holds as much as it may or takes no more.
    fn write(&self, name: &str, v: &[f32]) -> Result<PathBuf> {
        let bytes: &[u8] = bytemuck::cast_slice(v);
        let part = format!("part-{}", self.made.fetch_add(1, Ordering::Relaxed));
        let into = |dir: &Path| -> std::io::Result<PathBuf> {
            let (part, path) = (dir.join(&part), dir.join(name));
            let done = std::fs::write(&part, bytes).and_then(|()| std::fs::rename(&part, &path));
            if done.is_err() {
                std::fs::remove_file(&part).ok();
            }
            done.map(|()| path)
        };
        let disk = self.scratch.join(DISK);
        if (bytes.len() as u64) <= SMALL || !disk.is_dir() || self.held(bytes.len() as u64) {
            match into(&self.scratch) {
                Ok(path) => {
                    if bytes.len() as u64 > SMALL {
                        let mut written = lock(&self.written);
                        // several frames planned at once may write the same numbers
                        if written.iter().all(|f| f.0 != path) {
                            written.push((path.clone(), bytes.len() as u64));
                        }
                    }
                    return Ok(path);
                }
                Err(e) if !disk.is_dir() => return Err(e).with_context(|| format!("cannot write {}", self.scratch.join(name).display())),
                Err(_) => {}
            }
        }
        into(&disk).with_context(|| format!("cannot write {}", disk.join(name).display()))
    }

    /// Whether the scratch folder has room for `more` bytes, those mkr-post has read and taken away since not counted.
    fn held(&self, more: u64) -> bool {
        let mut written = lock(&self.written);
        let sum = |w: &[(PathBuf, u64)]| w.iter().map(|f| f.1).sum::<u64>();
        if sum(&written) + more > self.room {
            written.retain(|(p, _)| p.exists());
        }
        sum(&written) + more <= self.room
    }
}

impl Reads for Folder<'_> {
    fn frame(&self, g: i64) -> Option<String> {
        let path = if self.frames.contains(&g) {
            self.picture(g)
        } else {
            // single frames (`mk look`): what an effect reads of the cut lies beside them as plates
            Some(self.layer("plate", self.cut.cut_shot(g)?, g)).filter(|p| self.has(p))?
        };
        Some(path.to_string_lossy().into_owned())
    }

    fn figure(&self, key: &str, g: i64) -> Result<String> {
        self.named(self.layer("figure", key, g))
    }

    fn plate(&self, shot: &str, g: i64) -> Result<String> {
        if self.cut.in_force(shot, g) && self.frames.contains(&g) {
            return Ok(self.picture(g).to_string_lossy().into_owned());
        }
        self.named(self.layer("plate", shot, g))
    }

    fn bare(&self, key: &str, g: i64) -> Result<String> {
        self.named(self.layer("bare", key, g))
    }

    fn slot(&self, key: &str) -> usize {
        let mut slots = lock(&self.slots);
        slots.iter().position(|k| k == key).unwrap_or_else(|| {
            slots.push(key.to_owned());
            slots.len() - 1
        })
    }

    fn point(&self, slot: usize, g: i64) -> Result<Seen> {
        let key = lock(&self.slots)[slot].clone();
        self.point_at(&key, g)
    }

    fn cover(&self, key: &str, g: i64) -> Result<Cover<'_>> {
        let path = self.layer("figure", key, g);
        if !self.there(&path) {
            return Err(missing(format!("{}: layer missing or unreadable (mk render makes it)", path.display())));
        }
        let [w, h] = self.size;
        Ok(Cover { size: self.size, px: Cow::Owned(pngio::read_luma(&path, w, h)?) })
    }

    fn motion(&self, g: i64, block: f64) -> Result<Motion> {
        let key = (g, block.to_bits());
        let known = lock(&self.motions).get(&key).cloned();
        let m = match known {
            Some(m) => m,
            None => {
                let (moves, measure) = motion::blocks(&self.rgb(&self.picture(g - 1))?, &self.rgb(&self.picture(g))?, self.size, block);
                let path = self.write(&self.fresh("mosh"), &moves)?;
                lock(&self.motions).entry(key).or_insert(Arc::new((path, measure))).clone()
            }
        };
        let (path, motion::Measure { block, small, grid }) = &*m;
        Ok(Motion { path: path.to_string_lossy().into_owned(), block: *block, small: *small, grid: *grid })
    }

    fn font_file(&self, name: Option<&str>) -> Result<String> {
        Folder::font_file(self, name).map(|p| p.to_string_lossy().into_owned())
    }

    fn font(&self, name: Option<&str>) -> Result<Arc<Font>> {
        Font::open(Folder::font_file(self, name)?)
    }

    fn file(&self, path: &str) -> Result<String> {
        Ok(self.proj.path(path).to_string_lossy().into_owned())
    }

    fn photographs(&self, refs: &[Ref]) -> Result<Vec<String>> {
        Ok(self.outside.sprites(self.proj, refs)?.into_iter().map(|(p, _)| p.to_string_lossy().into_owned()).collect())
    }

    fn halves(&self, file: &str) -> Result<[String; 2]> {
        let own = || file.to_owned();
        Ok(match self.outside.other_eye(Path::new(file))? {
            None => [own(), own()],
            Some((Eye::Right, p)) => [own(), p.to_string_lossy().into_owned()],
            Some((Eye::Left, p)) => [p.to_string_lossy().into_owned(), own()],
        })
    }

    fn sprites(&self, refs: &[Ref]) -> Result<Vec<Arc<Sprite>>> {
        let name = serde_json::to_string(refs)?;
        if let Some(kept) = lock(&self.sprites).get(&name) {
            return Ok(kept.clone());
        }
        let read = |(path, eyes): (PathBuf, Option<serde_json::Value>)| Sprite::read(&path, eyes).map(Arc::new);
        let all = self.outside.sprites(self.proj, refs)?.into_iter().map(read).collect::<Result<Vec<_>>>()?;
        Ok(lock(&self.sprites).entry(name).or_insert(all).clone())
    }

    fn clip(&self, name: &str) -> Result<Clip> {
        self.video(name).map(|c| Clip::clone(&c))
    }

    fn shot(&self, shot: &Shot) -> Result<(footage::Clip, [u32; 2])> {
        let clip = self.video(shot.name)?;
        if shot.index >= clip.opencv.count {
            bail!("{}: frame {} is outside 0..{}", clip.opencv.path, shot.index, clip.opencv.count.saturating_sub(1));
        }
        let (_, size, at) = clips::placed(clip.size(), self.size, shot);
        // decoded and fitted when mkr-post reads it: every frame of a film is planned long before its turn
        let made = clips::Fitted::new(clip.opencv.clone(), self.size, Shot { name: "", ..shot.clone() }, self.ahead.clone());
        Ok((footage::Clip { path: String::new(), size, keep: false, made: Some(footage::Made(Arc::new(made))) }, at))
    }

    fn pixels(&self, clip: &Clip, index: u32) -> Result<Pixels<'_>> {
        Ok(Pixels { size: clip.size(), px: Cow::Owned(clips::rgb(&clip.opencv, index)?) })
    }

    fn drawn(&self, picture: &str, ops: Vec<Op>, [x0, y0, x1, y1]: [u32; 4]) -> Result<Vec<[f32; 3]>> {
        let w = self.size[0] as usize;
        let rows = (y0 as usize..y1 as usize).flat_map(|y| (x0 as usize..x1 as usize).map(move |x| y * w + x));
        let picture = Path::new(picture);
        if ops.is_empty() {
            let rgb = self.rgb(picture)?;
            return Ok(rows.map(|i| std::array::from_fn(|c| f32::from(rgb[3 * i + c]) / 255.0)).collect());
        }
        let layers = ops.iter().flat_map(|op| op.effect().inputs()).filter_map(|i| if let Input::Png(p, _) = i { Some(PathBuf::from(p)) } else { None });
        if let Some(p) = std::iter::once(picture.to_owned()).chain(layers).find(|p| !self.there(p)) {
            return Err(missing(format!("{}: not rendered", p.display())));
        }
        let px = super::still(self.size, &self.scratch, super::plain_job(0, picture, ops))?;
        Ok(rows.map(|i| [px[4 * i], px[4 * i + 1], px[4 * i + 2]]).collect())
    }

    fn stem(&self, timeline: &str, stem: &str) -> Result<Stem<'_>> {
        let song = self.songs.get(&(timeline.to_owned(), stem.to_owned()));
        let song = song.with_context(|| format!("the {stem} stem of {timeline} was not read"))?;
        Ok(Stem { samples: Cow::Borrowed(&song.samples), rate: song.rate, before: song.before })
    }

    fn hold(&self, transition: usize, grip: Option<usize>, g: i64) -> Result<[f64; 2]> {
        let t = self.cut.transitions.get(transition).with_context(|| format!("no transition {transition}"))?;
        let size = self.size.map(f64::from);
        match (post::torn(t, g, self.size, self.cut.fps), grip) {
            (Some(Op::Peel(p)), None) => Ok(p.corner(size)),
            (Some(Op::Tear(t)), Some(i)) if i < 2 => Ok(t.grips(size)[i]),
            _ => bail!("transition {transition} has nothing a hand could hold"),
        }
    }

    fn put(&self, tag: &str, v: Vec<f32>) -> Result<String> {
        // what mkr-post reads for one frame alone goes once it is read, so each asker gets a file of its own; those many
        // frames share are named by what they hold, and stay
        let one = tag.starts_with(ONCE);
        let name = if one { self.fresh("once") } else { blake3::hash(tag.as_bytes()).to_hex()[..24].to_owned() };
        // one of its own is written over what a run that was stopped left there
        let there = [self.scratch.join(&name), self.scratch.join(DISK).join(&name)].into_iter().find(|p| !one && p.is_file());
        let path = there.map_or_else(|| self.write(&name, &v), Ok)?;
        Ok(path.to_string_lossy().into_owned())
    }
}
