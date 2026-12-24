//! The entries of one output, and what planning them keeps for a whole film.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, anyhow, bail};
use mk_base::text::outline::Font;
use mk_base::{np, pyjson};
use mkr_post::fx::clip::Source;
use mkr_post::fx::Op;
use mkr_post::fx::columns::Hold;
use mkr_post::fx::recipe::{Recipe, Step};
use mkr_post::fx::rect::Rect;
use rayon::prelude::*;
use serde_json::Value;

use super::breathe::Pair;
use super::chk::Map;
use super::parts::{Affine, Center, Pivot, compose, move_at, move_matrix, placement};
use super::tiles::Tile;
use super::{Figure, Fx, Plan, frame_of, parts};

/// How the tag of numbers that are read once begins (Reads::put).
pub const ONCE: &str = "once-";

/// A layer or a file an effect needs that is not there: over gaps that effect alone is left out, else it is said.
#[derive(Debug)]
pub struct Missing(pub String);

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Missing {}

pub fn missing(what: impl Into<String>) -> anyhow::Error {
    Missing(what.into()).into()
}

/// A scene point as a camera sees it: where in the frame (fractions), how deep (metres), and the frame heights a metre
/// takes at its depth.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Seen {
    pub p: [f64; 2],
    pub depth: f64,
    pub m: f64,
}

/// A figure's coverage, 0..255 a pixel, row by row.
pub struct Cover<'a> {
    pub size: [u32; 2],
    pub px: Cow<'a, [u8]>,
}

/// The cut's motion from one frame to the next: how far each block moves, on a picture `small` px large, `block` of its px
/// a block.
pub struct Motion {
    pub path: String,
    pub block: u32,
    pub small: [u32; 2],
    pub grid: [u32; 2],
}

/// A video: what is known of it, and how its frames are read. `opencv`: read as OpenCV reads one whose colours are not
/// said, for the kinds that always drew it so.
#[derive(Debug, Clone)]
pub struct Clip {
    pub name: String,
    pub source: Source,
    pub opencv: Source,
    /// The grey video beside it that is white where it shows, read as OpenCV reads one.
    pub matte: Option<Source>,
}

/// A picture's RGB, 8 bits, row by row.
pub struct Pixels<'a> {
    pub size: [u32; 2],
    pub px: Cow<'a, [u8]>,
}

/// A separated track of the song: its samples, how many a second, and how many seconds of it lie before clip second 0.
pub struct Stem<'a> {
    pub samples: Cow<'a, [f32]>,
    pub rate: f64,
    pub before: f64,
}

impl Clip {
    /// `opencv` with the colours worked out exactly by its matrix, for what the card always drew: its films are made so.
    pub fn untagged(&self) -> Source {
        Source { loose: false, ..self.opencv.clone() }
    }

    pub fn size(&self) -> [u32; 2] {
        self.source.size
    }

    /// The frame it shows `t` seconds after one started `start` seconds in, at `rate`.
    pub fn index(&self, t: f64, start: f64, rate: f64, looped: bool) -> Result<u32> {
        let (fps, n) = (self.source.fps, i64::from(self.source.count));
        if !looped && (start * fps + 1e-6).floor() as i64 >= n {
            bail!("{}: in = {} s is past its end ({:.2} s, {n} frames at {} fps): an earlier `in`, or `loop = true`", self.name,
                  pyjson::g(start), n as f64 / fps, pyjson::g(fps));
        }
        let i = (((start + rate * t) * fps + 1e-6).floor() as i64).max(0);
        Ok(if looped { i % n } else { i.min(n - 1) } as u32)
    }
}

/// A frame of a video as an entry shows it, fitted to the output: filling it (`cover`, the part about `focus`) or whole in
/// it.
#[derive(Debug, Clone)]
pub struct Shot<'a> {
    pub name: &'a str,
    pub index: u32,
    pub entry: usize,
    pub cover: bool,
    pub focus: [f64; 2],
    pub mirror: bool,
    pub nearest: bool,
}

/// Where the pictures and layers of an output are, by the names mkr-post reads them by.
pub trait Reads: Sync {
    /// The cut's frame `g`, None when it is not there.
    fn frame(&self, g: i64) -> Option<String>;
    /// The layer of the figure named `key` ([`figure_key`]).
    fn figure(&self, key: &str, g: i64) -> Result<String>;
    /// What `shot` shows on frame `g`: its plate, or the cut's frame where it is the shot in the cut.
    fn plate(&self, shot: &str, g: i64) -> Result<String>;
    /// The picture rendered beside the frame for an entry (a turn's other look, a frame without a figure).
    fn bare(&self, key: &str, g: i64) -> Result<String>;
    /// The place `point` finds the projected points named `key` at.
    fn slot(&self, key: &str) -> usize;
    fn point(&self, slot: usize, g: i64) -> Result<Seen>;
    /// The coverage of the figure named `key`, read back: only where a span's one measure is taken from it.
    fn cover(&self, key: &str, g: i64) -> Result<Cover<'_>>;
    /// The cut's own motion from frame `g - 1` to `g`, measured in blocks of about `block` px of the frame.
    fn motion(&self, g: i64, block: f64) -> Result<Motion>;
    /// A font: a file, or an asset; None: the first asset tagged `mono`.
    fn font(&self, name: Option<&str>) -> Result<Arc<Font>>;
    /// The file of that font.
    fn font_file(&self, name: Option<&str>) -> Result<String>;
    /// A picture file of the project, by a path as mk.toml gives it.
    fn file(&self, path: &str) -> Result<String>;
    /// The pictures of a sprite source, each once in its order: slugs of the registry, files, globs, or every one with
    /// some tags. One that finds nothing is an error.
    fn sprites(&self, refs: &[crate::cut::portal::Sprite]) -> Result<Vec<Arc<super::tiles::Sprite>>>;
    /// The picture files of such a source, unread.
    fn photographs(&self, refs: &[crate::cut::portal::Sprite]) -> Result<Vec<String>>;
    /// A stereograph's two halves, left and right, `file` being one of them; one that is not known to have another: twice.
    fn halves(&self, file: &str) -> Result<[String; 2]>;
    /// The video named `name`: a file, or an asset.
    fn clip(&self, name: &str) -> Result<Clip>;
    /// A video's frame decoded and fitted, and where in the frame it lies.
    fn shot(&self, shot: &Shot) -> Result<(mkr_post::fx::footage::Clip, [u32; 2])>;
    /// A frame of a video as it is: only where a span's one measure is taken from it.
    fn pixels(&self, clip: &Clip, index: u32) -> Result<Pixels<'_>>;
    /// The pixels in `area` ([x0, y0, x1, y1]) of `picture`, a frame of the cut, with `ops` drawn on it, row by row.
    fn drawn(&self, picture: &str, ops: Vec<Op>, area: [u32; 4]) -> Result<Vec<[f32; 3]>>;
    fn stem(&self, timeline: &str, stem: &str) -> Result<Stem<'_>>;
    /// Where in the frame (fractions) the corner of the cut's peel `transition` is, or hand `grip` of its tear.
    fn hold(&self, transition: usize, grip: Option<usize>, g: i64) -> Result<[f64; 2]>;
    /// Numbers for mkr-post, by the name it is to read them by. A name says all they are made of: those put before under it
    /// are the same.
    fn put(&self, tag: &str, v: Vec<f32>) -> Result<String>;
}

/// The outputs of a project an entry is planned for.
#[derive(Debug, Clone)]
pub struct Outputs<'a> {
    pub name: Option<&'a str>,
    pub size: [u32; 2],
    pub fps: f64,
    pub frame0: i64,
    /// The first frame of the run: what an effect carries from frame to frame starts there.
    pub first: i64,
}

/// What an entry is prepared from, before the entries are taken up.
pub struct Setup<'a> {
    pub out: Outputs<'a>,
    pub px: f64,
    pub hits: Option<&'a Map>,
    /// The clip seconds of its hits, and those seconds as the frames they fall on.
    pub times: &'a [f64],
    pub on: &'a [f64],
    pub reads: &'a dyn Reads,
}

/// What a kind keeps for a whole film.
#[derive(Debug, Default)]
pub enum Film {
    #[default]
    None,
    /// Clip seconds of hits of its own, beside the entry's.
    Hits(Vec<f64>),
    Levels(Vec<f64>),
    Any(Box<dyn std::any::Any + Send + Sync>),
}

/// What planning an entry keeps.
struct Kept {
    /// The clip seconds of its hits, and those seconds as the frames they fall on.
    times: Vec<f64>,
    on: Vec<f64>,
    /// Its scene points, then those through a shot of its own.
    points: Vec<usize>,
    /// The names of its figure's layer (first, where it has `objects`) and of the others it reads.
    figures: Vec<String>,
    film: Film,
    pivot: OnceLock<Option<[f64; 2]>>,
    tall: OnceLock<Option<f64>>,
    middle: OnceLock<Option<[f64; 4]>>,
}

/// What `lock` holds, made on the first ask.
pub fn once<T>(lock: &OnceLock<T>, make: impl FnOnce() -> Result<T>) -> Result<&T> {
    if let Some(v) = lock.get() {
        return Ok(v);
    }
    let v = make()?;
    Ok(lock.get_or_init(|| v))
}

/// The entries of a cut over one output's frames.
pub struct FrameFx<'a> {
    pub fxs: Vec<&'a Fx>,
    pub size: [u32; 2],
    pub fps: f64,
    pub frame0: i64,
    pub first: i64,
    /// Pixels a pixel at 1080 on the short side takes.
    pub px: f64,
    pub reads: &'a dyn Reads,
    kept: Vec<Kept>,
    breath: Option<Breath<'a>>,
    /// The tiles made so far, by all they are made of.
    tiles: Mutex<HashMap<String, Arc<OnceLock<Tile>>>>,
}

/// A palette on its way to another.
struct Breath<'a> {
    /// Entry by entry, those with a colour of it.
    pairs: Vec<Option<Pair<'a>>>,
    mix: &'a (dyn Fn(i64) -> f64 + Sync),
}

/// The name of a figure's layer: collages of the same figure share it.
pub fn figure_key(f: &Figure) -> String {
    crate::cut::figure_key(&f.objects, f.shot.as_deref())
}

impl<'a> FrameFx<'a> {
    pub fn new(fxs: &'a [Fx], out: Outputs<'a>, hits: Option<&'a Map>, reads: &'a dyn Reads) -> Result<FrameFx<'a>> {
        let px = f64::from(out.size[0].min(out.size[1])) / 1080.0;
        let entries: Vec<&'a Fx> = fxs.iter().map(|f| f.for_output(out.name)).collect();
        let kept = entries.iter().map(|fx| Self::keep(fx, &out, px, hits, reads)).collect::<Result<Vec<_>>>()?;
        let Outputs { size, fps, frame0, first, .. } = out;
        Ok(FrameFx { fxs: entries, size, fps, frame0, first, px, reads, kept, breath: None, tiles: Mutex::default() })
    }

    /// The same entries, their colours on their way to those of `others` (the entries planned with the other palette):
    /// `mix`, 0..1, on each frame.
    pub fn breathing(mut self, fxs: &'a [Fx], others: &'a [Fx], output: Option<&str>, mix: &'a (dyn Fn(i64) -> f64 + Sync)) -> Result<Self> {
        let pair = |(a, b): (&'a Fx, &'a Fx)| Pair::new(a.for_output(output), b.for_output(output));
        self.breath = Some(Breath { pairs: fxs.iter().zip(others).map(pair).collect::<Result<_>>()?, mix });
        Ok(self)
    }

    /// The entry as `frame` draws it.
    pub fn entry_at(&self, fx: &'a Fx, frame: i64) -> Result<Cow<'a, Fx>> {
        match self.breath.as_ref().and_then(|b| b.pairs[fx.index].as_ref().map(|p| (p, b.mix))) {
            Some((p, mix)) => p.at(mix(frame)),
            None => Ok(Cow::Borrowed(fx)),
        }
    }

    fn keep(fx: &Fx, out: &Outputs, px: f64, hits: Option<&Map>, reads: &dyn Reads) -> Result<Kept> {
        let lane = fx.map.get("lane").is_some_and(|l| !l.is_null());
        let times = if lane || fx.map.get("times").is_some_and(Value::is_array) { fx.hit_times(hits)? } else { Vec::new() };
        let on: Vec<f64> = times.iter().map(|t| (frame_of(*t, out.fps, out.frame0) - out.frame0) as f64 / out.fps).collect();
        let own = fx.own_points().into_iter().map(|(k, _, s)| (k, s));
        let points = fx.points().into_iter().map(|(k, _)| (k, None)).chain(own).map(|(k, _)| reads.slot(&k)).collect();
        let mut figures = Vec::new();
        if !fx.objects.is_empty() {
            figures.push(figure_key(&fx.figure()));
        }
        figures.extend(fx.figures().iter().map(figure_key));
        let film = fx.plan().prepare(&Setup { out: out.clone(), px, hits, times: &times, on: &on, reads }, fx)?;
        Ok(Kept { times, on, points, figures, film, pivot: OnceLock::new(), tall: OnceLock::new(), middle: OnceLock::new() })
    }

    /// The tile named `tag`, which says all it is made of: made once.
    pub fn tile(&self, tag: &str, make: impl FnOnce() -> Result<Tile>) -> Result<Tile> {
        let kept = self.tiles.lock().unwrap().entry(tag.to_owned()).or_default().clone();
        once(&kept, make).cloned()
    }

    /// The clip second of `frame`.
    pub fn t(&self, frame: i64) -> f64 {
        (frame - self.frame0) as f64 / self.fps
    }

    pub fn wh(&self) -> [f64; 2] {
        self.size.map(f64::from)
    }

    /// The entries on `frame`, in table order.
    pub fn at_frame(&self, frame: i64) -> impl Iterator<Item = &'a Fx> {
        self.fxs.iter().copied().filter(move |f| f.on(frame))
    }

    /// The clip seconds `fx` fires or steps on.
    pub fn times(&self, fx: &Fx) -> &[f64] {
        &self.kept[fx.index].times
    }

    /// The same as the frames they fall on, in seconds.
    pub fn on_frames(&self, fx: &Fx) -> &[f64] {
        &self.kept[fx.index].on
    }

    pub fn film(&self, fx: &Fx) -> &Film {
        &self.kept[fx.index].film
    }

    /// How many hits have come by `frame`: those on a frame after the span's first.
    pub fn step(&self, fx: &Fx, frame: i64) -> i64 {
        let hits = self.times(fx).iter().map(|t| frame_of(*t, self.fps, self.frame0));
        hits.filter(|g| fx.f0 < *g && *g <= frame).count() as i64
    }

    /// Point `i` of the entry's (`Plan::points`, then `own_points`) on `frame`.
    pub fn seen(&self, fx: &Fx, i: usize, frame: i64) -> Result<Seen> {
        self.reads.point(self.kept[fx.index].points[i], frame)
    }

    /// The same, in px, with the frame heights a metre takes there.
    pub fn point(&self, fx: &Fx, i: usize, frame: i64) -> Result<([f64; 2], f64)> {
        let s = self.seen(fx, i, frame)?;
        let [w, h] = self.wh();
        Ok(([s.p[0] * w - 0.5, s.p[1] * h - 0.5], s.m))
    }

    /// An effect's `center` on `frame`, px, and the frame heights a metre takes there (0: a place of the frame).
    pub fn at(&self, fx: &Fx, c: &Center, frame: i64) -> Result<([f64; 2], f64)> {
        match c {
            Center::Frame { at } => Ok((self.place(*at), 0.0)),
            Center::Point { .. } => self.point(fx, 0, frame),
        }
    }

    /// A place of the frame in px.
    pub fn place(&self, at: [f64; 2]) -> [f64; 2] {
        let [w, h] = self.wh();
        [at[0] * w - 0.5, at[1] * h - 0.5]
    }

    pub fn frame(&self, g: i64) -> Option<String> {
        (g >= self.frame0).then(|| self.reads.frame(g)).flatten()
    }

    /// The layer of figure `i` of the entry's on `frame`.
    pub fn figure(&self, fx: &Fx, i: usize, frame: i64) -> Result<String> {
        self.reads.figure(self.figure_name(fx, i)?, frame)
    }

    pub fn figure_name(&self, fx: &Fx, i: usize) -> Result<&str> {
        let f = self.kept[fx.index].figures.get(i);
        f.map(String::as_str).ok_or_else(|| anyhow!("{}: no figure {i}", fx.what()))
    }

    /// Numbers of a frame's own for mkr-post.
    pub fn put(&self, tag: std::fmt::Arguments, v: Vec<f32>) -> Result<String> {
        self.reads.put(&tag.to_string(), v)
    }

    /// Numbers for an input mkr-post reads once and deletes (Input::F32): a file of its own each time it is asked for, as
    /// a frame that is held or shown again is planned again.
    pub fn hand(&self, tag: std::fmt::Arguments, v: Vec<f32>) -> Result<String> {
        self.put(format_args!("{ONCE}{tag}"), v)
    }

    /// The pixel a figure turns and scales about, where it is not given: found on it on the span's first frame.
    pub fn pivot(&self, fx: &Fx, f: &parts::Stand) -> Result<[f64; 2]> {
        let which = match &f.pivot {
            Pivot::At(p) => return Ok(self.place(*p)),
            Pivot::Found(which) => which,
        };
        let kept = &self.kept[fx.index].pivot;
        if kept.get().is_none() {
            let c = self.reads.cover(self.figure_name(fx, 0)?, fx.f0)?;
            let _ = kept.set(if which == "center" { centroid(&c) } else { bounds(&c, 128).map(|b| [(b[0] + b[2] - 1.0) / 2.0, b[3] - 0.5]) });
        }
        kept.get().copied().flatten().ok_or_else(|| {
            anyhow!("{}: pivot '{which}': the figure is not in the frame on the span's first frame ({}): give pivot = [x, y]",
                    fx.what(), fx.f0)
        })
    }

    /// The map that sets a figure into the frame by `at` and `height` (one for the whole span), and where its pivot lands.
    pub fn placing(&self, fx: &Fx, f: &parts::Stand) -> Result<Option<(Affine, [f64; 2])>> {
        if !f.placed() {
            return Ok(None);
        }
        let a = self.pivot(fx, f)?;
        let s = match f.height {
            None => 1.0,
            Some(height) => height * self.wh()[1] / self.tall(fx)?,
        };
        let to = f.at.map_or(a, |at| self.place(at));
        Ok(Some((placement(a, to, s), to)))
    }

    /// The height of the figure in px on the span's first frame.
    pub fn tall(&self, fx: &Fx) -> Result<f64> {
        let kept = &self.kept[fx.index].tall;
        if kept.get().is_none() {
            let c = self.reads.cover(self.figure_name(fx, 0)?, fx.f0)?;
            let _ = kept.set(bounds(&c, 128).map(|b| b[3] - b[1]));
        }
        kept.get().copied().flatten().ok_or_else(|| {
            anyhow!("{}: height: the figure is not in the frame on the span's first frame ({}), which sizes it", fx.what(), fx.f0)
        })
    }

    /// The middle of the box of the entry's figure on the span's first frame.
    pub fn middle(&self, fx: &Fx) -> Result<[f64; 2]> {
        let kept = once(&self.kept[fx.index].middle, || Ok(bounds(&self.reads.cover(self.figure_name(fx, 0)?, fx.f0)?, 1)))?;
        kept.map(|[x0, y0, x1, y1]| [(x0 + x1) / 2.0 - 0.5, (y0 + y1) / 2.0 - 0.5]).ok_or_else(|| {
            anyhow!("{}: the figure is not in the frame on the span's first frame ({}), which places it", fx.what(), fx.f0)
        })
    }

    /// The map that sets a figure into the frame on `frame` and moves it by its keys; None: it is left where it stands.
    pub fn pose(&self, fx: &Fx, f: &parts::Stand, frame: i64) -> Result<Option<Affine>> {
        self.pose_at(fx, f, self.t(frame))
    }

    /// The same at clip second `t`.
    pub fn pose_at(&self, fx: &Fx, f: &parts::Stand, t: f64) -> Result<Option<Affine>> {
        let placed = self.placing(fx, f)?;
        let mv = move_at(&f.keys, t, 0.5 / self.fps);
        if mv == parts::Move::REST {
            return Ok(placed.map(|p| p.0));
        }
        let pivot = match placed {
            Some((_, p)) => p,
            None => self.pivot(fx, f)?,
        };
        let k = move_matrix(mv, pivot, self.wh()[1]);
        Ok(Some(placed.map_or(k, |(m, _)| compose(&k, &m))))
    }

    /// The ops of entry `fx` on `frame`, added to `out`; false when mkr-post does not draw it there. A `rect` brackets
    /// them unless the kind draws it itself.
    pub fn ops(&self, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let n = out.len();
        let plan: &dyn Plan = fx.plan();
        let Some(rect) = fx.rect.filter(|_| !plan.draws_rect()) else {
            return plan.ops(self, fx, frame, out);
        };
        out.push(Op::Rect(Rect::Begin));
        let drawn = plan.ops(self, fx, frame, out)?;
        if !drawn || out.len() == n + 1 {
            out.truncate(n);
            return Ok(drawn);
        }
        let (rows, cols) = rect_ramps(self.size, rect, fx.feather * self.px);
        let ramps = [rows, cols].concat();
        let count = ramps.len();
        out.push(Op::Rect(Rect::End { ramps: self.put(format_args!("rect-{}", fx.index), ramps)?, count }));
        Ok(true)
    }

    /// The cut's frame `g` as it reaches entry `fx`, drawn by itself whatever is kept of it: the frame its picture is of, and
    /// the ops of the entries before on it.
    pub fn reached(&self, fx: &Fx, g: i64) -> Result<(i64, Vec<Op>)> {
        self.reaches(fx, fx.index, g)
    }

    fn reaches(&self, fx: &Fx, upto: usize, g: i64) -> Result<(i64, Vec<Op>)> {
        /// Added to a film's entry for the print of a frame drawn by itself.
        const APART: u32 = 1 << 16;
        let (mut of, mut out) = (g, Vec::new());
        for e in self.at_frame(g).filter(|e| e.index < upto) {
            let mut drawn;
            if let super::Body::Film(b) = &*e.body {
                // a film shows the print of the frame its step was taken on, whatever was drawn on this one
                let taken = b.taken(e, g);
                drawn = e.share(self.t(g)) >= 1.0 && e.rect.is_none() || taken == g;
                if drawn {
                    if taken != g {
                        (of, out) = self.reaches(fx, e.index, taken)?;
                    }
                    let from = out.len();
                    drawn = self.ops(e, taken, &mut out)?;
                    for op in &mut out[from..] {
                        if let Op::Film(f) = op {
                            // its print is kept apart from the one the cut goes on with
                            f.entry += APART * (fx.index as u32 + 1);
                            f.strength = e.share(self.t(g));
                        }
                    }
                }
            } else {
                let from = out.len();
                drawn = self.ops(&*self.entry_at(e, g)?, g, &mut out)?;
                let own = &out[from.min(out.len())..];
                drawn &= !own.iter().any(|op| goes_on(op, g == e.f0, own));
                // what it keeps for frames after is nobody's here
                let used: Vec<bool> = own.iter().map(|op| !matches!(op, Op::Hold(h) if !own.iter().any(|o| reads(o, &h.key)))).collect();
                let mut used = used.into_iter();
                let mut i = 0;
                out.retain(|_| {
                    i += 1;
                    i <= from || used.next().unwrap_or(true)
                });
            }
            if !drawn {
                bail!("{}: frame {g} as it reaches it: {} is not drawn on a frame by itself", fx.what(), e.what());
            }
        }
        Ok((of, out))
    }

    /// What `draw` adds to `out`, mixed with the picture as it was by `s`.
    pub fn mixed(&self, fx: &Fx, s: f64, out: &mut Vec<Op>, draw: impl FnOnce(&mut Vec<Op>) -> Result<()>) -> Result<()> {
        self.over_itself(fx, out, draw, &[("s", s)], "return mix(was(p), in_(p), s);")
    }

    /// What `draw` adds to `out`, put together with the picture as it was by `code`: `was(p)` that, `in_(p)` what is drawn.
    pub fn over_itself(&self, fx: &Fx, out: &mut Vec<Op>, draw: impl FnOnce(&mut Vec<Op>) -> Result<()>, values: &[(&'static str, f64)],
                       code: &'static str) -> Result<()> {
        let (key, frame) = (format!("mixed{}", fx.index), 0);
        out.push(Op::Hold(Hold { key: key.clone(), frame }));
        draw(out)?;
        let mix = Step::Formula { to: "out".into(), size: None, area: None, reads: vec!["was".into(), "in".into()],
                                  values: values.iter().map(|(k, v)| ((*k).into(), *v as f32)).collect(), code: code.into() };
        out.push(Op::Recipe(Recipe { files: Vec::new(), steps: vec![Step::Kept { key, frame, to: "was".into() }, mix], of: None }));
        Ok(())
    }

    /// The ops of every entry on `frame`, in table order. An entry mkr-post does not draw is an error that names it.
    pub fn frame_ops(&self, frame: i64) -> Result<Vec<Op>> {
        let mut out = Vec::new();
        for fx in self.at_frame(frame) {
            if !self.ops(&*self.entry_at(fx, frame)?, frame, &mut out)? {
                bail!("{} on frame {frame}: not drawn by mkr-post", fx.what());
            }
        }
        Ok(out)
    }

    /// `frame_ops` of many frames, planned on every core.
    pub fn film_ops(&self, frames: &[i64]) -> Vec<Result<Vec<Op>>> {
        frames.par_iter().map(|f| self.frame_ops(*f)).collect()
    }
}

/// Whether an op reads the picture kept under `key`.
fn reads(op: &Op, key: &str) -> bool {
    match op {
        Op::Recipe(r) => r.steps.iter().any(|s| matches!(s, Step::Kept { key: k, .. } if k == key)),
        Op::Sheet(s) => s.kept.as_ref().is_some_and(|k| k.0 == key),
        _ => false,
    }
}

/// Whether an op goes on from what a frame before left; `first`: it is on its span's first frame; `own`: the ops it is of.
fn goes_on(op: &Op, first: bool, own: &[Op]) -> bool {
    let here = |key: &str| own.iter().any(|o| matches!(o, Op::Hold(h) if h.key == key));
    match op {
        // a mosh that was given the frame it starts from takes every step since
        Op::Mosh(m) => !first && (m.start.is_none() && m.plate.is_none() || m.flow.is_some()),
        Op::Recipe(r) => r.steps.iter().any(|s| matches!(s, Step::Kept { key, .. } if !here(key))),
        Op::Paintapp(p) => p.held.as_ref().is_some_and(|h| !h.hold),
        _ => false,
    }
}

/// The box [x0, y0, x1, y1] round what a figure covers by `least` (1..255) or more.
pub fn bounds(c: &Cover, least: u8) -> Option<[f64; 4]> {
    let w = c.size[0] as usize;
    let (mut lo, mut hi, mut top, mut bottom) = (w, 0, None, 0);
    for (y, r) in c.px.chunks_exact(w).enumerate() {
        let Some(a) = r.iter().position(|v| *v >= least) else { continue };
        lo = lo.min(a);
        hi = hi.max(w - r.iter().rev().position(|v| *v >= least).unwrap_or(0));
        top.get_or_insert(y);
        bottom = y + 1;
    }
    top.map(|t| [lo as f64, t as f64, hi as f64, bottom as f64])
}

/// A figure's centroid by coverage.
pub fn centroid(c: &Cover) -> Option<[f64; 2]> {
    let (mut m, mut mx, mut my, mut half) = (0.0, 0.0, 0.0, false);
    for (y, r) in c.px.chunks_exact(c.size[0] as usize).enumerate() {
        let (mut s, mut sx) = (0u64, 0u64);
        for (x, v) in r.iter().enumerate() {
            s += u64::from(*v);
            sx += u64::from(*v) * x as u64;
            half |= *v >= 128;
        }
        m += s as f64;
        mx += sx as f64;
        my += s as f64 * y as f64;
    }
    (half && m >= 255.0).then(|| [mx / m, my / m])
}

/// How much of each row and each column a rect (frame fractions) holds, its edge `feather` px soft (a pixel: the
/// product of its row's and its column's); a side on the frame's own edge stays hard.
pub fn rect_ramps(size: [u32; 2], rect: [f64; 4], feather: f64) -> (Vec<f32>, Vec<f32>) {
    let ramp = |n: u32, a: f64, b: f64| -> Vec<f32> {
        let (an, bn, f) = ((a * f64::from(n)) as f32, (b * f64::from(n)) as f32, feather as f32);
        let x = (0..n).map(|i| i as f32);
        if feather <= 0.0 {
            return x.map(|x| ((x + 1.0).min(bn) - x.max(an)).clamp(0.0, 1.0)).collect();
        }
        x.map(|x| {
            let lo = if a > 0.0 { x + 0.5 - an } else { f32::INFINITY };
            let hi = if b < 1.0 { bn - x - 0.5 } else { f32::INFINITY };
            let u = (lo.min(hi) / f + 0.5).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        })
        .collect()
    };
    (ramp(size[1], rect[1], rect[3]), ramp(size[0], rect[0], rect[2]))
}

/// The box of pixels a rect with its soft edge touches: [x0, y0, x1, y1].
pub fn rect_box(size: [u32; 2], rect: [f64; 4], feather: f64) -> [u32; 4] {
    let [w, h] = size.map(f64::from);
    let f = feather / 2.0 + 1.0;
    let lo = |v: f64| (v - f).floor().max(0.0) as u32;
    let hi = |v: f64, n: u32| ((v + f).ceil() as u32).min(n);
    [lo(rect[0] * w), lo(rect[1] * h), hi(rect[2] * w, size[0]), hi(rect[3] * h, size[1])]
}

/// The box of the frame `reach` px round `points`: [x0, y0, x1, y1]; None: out of the frame.
pub fn around(points: &[[f64; 2]], size: [u32; 2], reach: f64) -> Option<[u32; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in points {
        b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
    }
    let lo = |v: f64| (v - reach).floor().max(0.0);
    let hi = |v: f64, n: u32| ((v + reach).ceil() + 1.0).min(f64::from(n));
    let [x0, y0, x1, y1] = [lo(b[0]), lo(b[1]), hi(b[2], size[0]), hi(b[3], size[1])];
    (x1 > x0 && y1 > y0).then(|| [x0, y0, x1, y1].map(|v| v as u32))
}

/// Python's `round` to a whole number: a tie goes to the even one.
pub(crate) fn round(v: f64) -> i64 {
    np::rint(v) as i64
}
