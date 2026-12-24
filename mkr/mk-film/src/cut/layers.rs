//! What the cut's effects need drawn beside its own frames: another shot's plates, a figure's coverage, a shot with
//! objects hidden, points of the scene seen through a camera. Grade A.
//!
//! The distinct layers are few (a film's have some dozens) and each is on hundreds of frames, so a layer is made once and
//! a frame holds numbers.

use super::insert::{Insert, Shape};
use super::transition::{Centre, Motion};
use super::{CutPlan, quad};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// One layer of a frame. `key` names what is hidden, covered or projected: layers of the same key are the same picture.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Item {
    /// The shot through its own camera and look, where another shot is in the cut.
    Plate { shot: String },
    /// A flat shot's figure alone, and the shot without it.
    Matte { shot: String },
    /// The shot with the objects `hide` matches gone; `own`: in its own look, whatever window is on.
    Bare {
        shot: String,
        key: String,
        hide: Vec<String>,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        own: bool,
    },
    /// The world point `expr` through the shot's camera.
    Point { key: String, expr: String, shot: String },
    /// The coverage of the objects alone, through the shot's camera.
    Figure { key: String, objects: Vec<String>, shot: String },
}

impl Item {
    pub fn shot(&self) -> &str {
        match self {
            Item::Plate { shot }
            | Item::Matte { shot }
            | Item::Bare { shot, .. }
            | Item::Point { shot, .. }
            | Item::Figure { shot, .. } => shot,
        }
    }
}

/// Objects whose coverage an effect reads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Figure {
    pub key: String,
    pub objects: Vec<String>,
}

/// The name of the layer that holds the coverage of the objects `patterns` match, seen through `shot` when it is not the
/// one in the cut: the same objects have one layer however many effects read them.
pub fn figure_key<S: AsRef<str>>(patterns: &[S], shot: Option<&str>) -> String {
    let mut names: Vec<&str> = patterns.iter().map(AsRef::as_ref).collect();
    names.sort_unstable();
    let mut h = blake3::Hasher::new();
    for n in names {
        h.update(n.as_bytes()).update(b"\n");
    }
    if let Some(s) = shot {
        h.update(b"@").update(s.as_bytes());
    }
    format!("f{}", &h.finalize().to_hex()[..10])
}

/// A point of the scene an effect reads through a shot of its own (`None`: the shot in the cut).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnPoint {
    pub key: String,
    pub expr: String,
    pub shot: Option<String>,
    /// The frames it is read on, when they are not the ones the effect's figure is.
    pub frames: Option<Vec<i64>>,
}

/// What one frame effect reads of the cut, as its own module says once.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FxReads {
    pub index: usize,
    pub kind: String,
    /// The frames it is on, `f0 .. f1`.
    pub f0: i64,
    pub f1: i64,
    /// The only shots it is drawn on, wherever they show.
    pub shots: Option<Vec<String>>,
    /// The shot its figure is seen in, when it is not the one in the cut.
    pub shot: Option<String>,
    /// Points through the shot in the cut: (key, expression).
    pub points: Vec<(String, String)>,
    pub own_points: Vec<OwnPoint>,
    /// Its figure, also on the frames it reads.
    pub figure: Option<Figure>,
    /// A key's outline: another figure, on the same frames.
    pub outline: Option<Figure>,
    /// Figures read on its own frames alone.
    pub figures: Vec<Figure>,
    /// The shot without these objects, also on the frames it reads.
    pub bare: Option<Figure>,
    /// Another shot a key shows.
    pub plate: Option<String>,
    /// The key under which the shot in its own look is read (a turn from one look to the other).
    pub own_look: Option<String>,
    /// Whether it reads its own points on the frames before that it reads.
    pub points_before: bool,
    /// The span the cut narrowed to `shots`: the frames it is on their plates.
    #[serde(skip)]
    pub on_plates: (i64, i64),
}

/// The frames an effect reads, which change from frame to frame.
pub trait FxTimes {
    /// The other frames effect `fx` (its place in the plan) reads on `frame`.
    fn sources(&self, fx: usize, frame: i64) -> Result<Vec<i64>>;
    /// Whether it shows `frame`, one it reads, as it reached the effect.
    fn held(&self, fx: usize, frame: i64) -> bool;
    /// The frames before `frame` on which a tied thread's point is read.
    fn looks_back(&self, fx: usize, frame: i64) -> std::ops::Range<i64>;
    /// The frames whose finished sticker a zap's ghost is made of, with the sheet that lays it.
    fn ghosts(&self, fx: usize, frame: i64) -> Vec<(i64, usize)>;
}

/// The layers of a stretch of the clip: a frame's are `of(frame)`, in the order the effects ask for them.
#[derive(Clone, Debug, Default)]
pub struct Layers {
    pub items: Vec<Item>,
    /// By frame, the numbers of its items.
    frames: BTreeMap<i64, Vec<u32>>,
}

impl Layers {
    /// One more item of a frame, unless it has it.
    pub fn put(&mut self, frame: i64, item: Item) {
        let n = self.items.iter().position(|i| *i == item).unwrap_or_else(|| {
            self.items.push(item);
            self.items.len() - 1
        });
        let of = self.frames.entry(frame).or_default();
        if !of.contains(&(n as u32)) {
            of.push(n as u32);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn of(&self, frame: i64) -> impl ExactSizeIterator<Item = &Item> {
        self.ids(frame).iter().map(|i| &self.items[*i as usize])
    }

    /// The numbers of a frame's items (`items`).
    pub fn ids(&self, frame: i64) -> &[u32] {
        self.frames.get(&frame).map_or(&[], Vec::as_slice)
    }

    /// Every frame with layers, in order.
    pub fn frames(&self) -> impl Iterator<Item = i64> {
        self.frames.keys().copied()
    }

    /// The first and last frame each shot is drawn on outside the cut's own frames: what its camera must be keyed over.
    pub fn needs(&self) -> BTreeMap<&str, [i64; 2]> {
        let mut out = BTreeMap::new();
        for (f, ids) in &self.frames {
            for i in ids {
                let item = &self.items[*i as usize];
                if matches!(item, Item::Plate { .. } | Item::Matte { .. } | Item::Bare { .. }) {
                    let e = out.entry(item.shot()).or_insert([*f, *f]);
                    *e = [e[0].min(*f), e[1].max(*f)];
                }
            }
        }
        out
    }
}

/// Layers being gathered.
struct Gather<'a> {
    out: Layers,
    numbers: HashMap<Item, u32>,
    want: Option<&'a [i64]>,
}

impl Gather<'_> {
    fn number(&mut self, item: Item) -> u32 {
        if let Some(n) = self.numbers.get(&item) {
            return *n;
        }
        let n = self.out.items.len() as u32;
        self.out.items.push(item.clone());
        self.numbers.insert(item, n);
        n
    }

    fn wanted(&self, frame: i64) -> bool {
        self.want.is_none_or(|w| w.binary_search(&frame).is_ok())
    }

    fn put(&mut self, frame: i64, n: u32) {
        let at = self.out.frames.entry(frame).or_default();
        if !at.contains(&n) {
            at.push(n);
        }
    }

    fn add(&mut self, frame: i64, n: u32) {
        if self.wanted(frame) {
            self.put(frame, n);
        }
    }

    /// [`Gather::add`] of several, no two the same.
    fn add_all(&mut self, frame: i64, of: &[u32]) {
        if self.wanted(frame) {
            let at = self.out.frames.entry(frame).or_default();
            let had = at.len();
            at.reserve(of.len());
            for n in of {
                if !at[..had].contains(n) {
                    at.push(*n);
                }
            }
        }
    }
}

/// A layer that differs only by the shot in the cut: made once a shot.
struct PerShot<F> {
    make: F,
    made: Vec<Option<u32>>,
}

impl<F: Fn(&str) -> Item> PerShot<F> {
    fn new(plan: &CutPlan, make: F) -> Self {
        PerShot { make, made: vec![None; plan.cuts.len()] }
    }

    fn at(&mut self, g: &mut Gather, plan: &CutPlan, frame: i64) -> Option<u32> {
        let c = plan.cut_at(frame)?;
        Some(*self.made[c].get_or_insert_with(|| g.number((self.make)(&plan.cuts[c].name))))
    }
}

/// Where an effect's figure is seen from: its own shot, or whichever is in the cut.
fn figure<'a>(plan: &CutPlan, fig: &'a Figure, shot: Option<&'a str>) -> PerShot<impl Fn(&str) -> Item + 'a> {
    PerShot::new(plan, move |cut| Item::Figure {
        key: fig.key.clone(),
        objects: fig.objects.clone(),
        shot: shot.unwrap_or(cut).to_owned(),
    })
}

fn at(p: &(String, String), shot: &str) -> Item {
    Item::Point { key: p.0.clone(), expr: p.1.clone(), shot: shot.to_owned() }
}

impl CutPlan {
    /// The layers to render, of every frame or of `frames` (sorted) alone. `reads` and `times` are the frame effects',
    /// in the plan's order.
    pub fn demands_of(&self, frames: Option<&[i64]>, reads: &[FxReads], times: &dyn FxTimes) -> Result<Layers> {
        let mut g = Gather { out: Layers::default(), numbers: HashMap::new(), want: frames };
        let plate = |g: &mut Gather, f: i64, shot: &str, n: u32| {
            if !self.in_force(shot, f) {
                g.add(f, n);
            }
        };
        for tr in &self.transitions {
            if matches!(tr.motion, Motion::Spin(_) | Motion::Melt(_)) || tr.still().is_some() {
                continue; // the cut's own frames turned or melted, or the loop's wrap
            }
            let window = tr.first..=tr.last;
            let grow = match &tr.motion {
                Motion::Expand(m) | Motion::Collapse(m) => Some(m),
                _ => None,
            };
            let matte = tr.matte.as_ref().map(|s| g.number(Item::Matte { shot: s.clone() }));
            let point = |expr: &str, shot: &str| Item::Point {
                key: format!("t{}", tr.index),
                expr: expr.to_owned(),
                shot: shot.to_owned(),
            };
            let centre = match (grow.map(|m| &m.center), &tr.matte) {
                (Some(Centre::Point { expr }), Some(m)) => Some(g.number(point(expr, m))),
                _ => None,
            };
            let other = tr.plate.as_ref().map(|s| (s, g.number(Item::Plate { shot: s.clone() })));
            for f in window.clone() {
                if let (Some(_), Some(m)) = (grow, matte) {
                    g.add(f, m);
                }
                if let Some((shot, n)) = other {
                    plate(&mut g, f, shot, n);
                }
                if let Some(c) = centre {
                    g.add(f, c);
                }
            }
            // what holds the cut from the window's first frame, whichever of its frames are asked for
            let first = match &tr.motion {
                Motion::Slice(_) => matte,
                Motion::Shatter(s) => match &s.center {
                    Centre::Point { expr } => Some(g.number(point(expr, &tr.out))),
                    _ => None,
                },
                _ => None,
            };
            if let Some(n) = first
                && window.clone().any(|f| g.wanted(f))
            {
                g.put(tr.first, n);
            }
        }
        for ins in &self.inserts {
            self.insert_layers(ins, reads, &mut g);
        }
        for gl in &self.glitches {
            let n = g.number(Item::Bare {
                shot: gl.host.clone(),
                key: format!("g{}", gl.index),
                hide: gl.objects.clone(),
                own: false,
            });
            for f in gl.f0..gl.f1 {
                g.add(f, n);
            }
        }
        for (i, fx) in reads.iter().enumerate() {
            self.fx_layers(i, fx, times, &mut g)?;
        }
        g.out.frames.retain(|_, ids| !ids.is_empty());
        Ok(g.out)
    }

    fn insert_layers(&self, ins: &Insert, reads: &[FxReads], g: &mut Gather) {
        let anchor = match &ins.shape {
            Shape::Thought(s) => Some(&s.anchor),
            Shape::Iris(s) => Some(&s.anchor),
            Shape::Split(_) => None,
            Shape::Quad(q) => {
                for f in ins.f0..ins.f1 {
                    if !g.wanted(f) {
                        continue;
                    }
                    for shot in self.quad_plates(ins, q, f, reads) {
                        if !self.in_force(&shot, f) {
                            let n = g.number(Item::Plate { shot });
                            g.put(f, n);
                        }
                    }
                    for item in quad_items(ins, q, f, reads) {
                        let n = g.number(item);
                        g.put(f, n);
                    }
                }
                return;
            }
        };
        let anchor = anchor.map(|expr| {
            g.number(Item::Point { key: format!("i{}", ins.index), expr: expr.clone(), shot: ins.host.clone() })
        });
        let shot = ins.shot().map(|s| (s, g.number(Item::Plate { shot: s.to_owned() })));
        for f in ins.f0..ins.f1 {
            if let Some((s, n)) = shot
                && !self.in_force(s, f)
            {
                g.add(f, n);
            }
            if let Some(n) = anchor {
                g.add(f, n);
            }
        }
    }

    fn fx_layers(&self, i: usize, fx: &FxReads, times: &dyn FxTimes, g: &mut Gather) -> Result<()> {
        let span = fx.f0..fx.f1;
        if !fx.points.is_empty() {
            // numbered a point at a time, put a frame at a time: an effect may read a hundred points on each
            let mut runs: Vec<(usize, std::ops::Range<i64>)> = Vec::new();
            for f in span.clone() {
                let Some(c) = self.cut_at(f) else { continue };
                match runs.last_mut() {
                    Some((of, run)) if *of == c => run.end = f + 1,
                    _ => runs.push((c, f..f + 1)),
                }
            }
            let mut numbers: Vec<Vec<u32>> = vec![Vec::with_capacity(fx.points.len()); runs.len()];
            for p in &fx.points {
                for ((c, _), of) in runs.iter().zip(&mut numbers) {
                    let n = g.number(at(p, &self.cuts[*c].name));
                    if !of.contains(&n) {
                        of.push(n);
                    }
                }
            }
            for ((_, run), of) in runs.into_iter().zip(&numbers) {
                for f in run {
                    g.add_all(f, of);
                }
            }
        }
        // its frames and, after each, those it reads
        let mut reads: Vec<Vec<i64>> = Vec::new();
        if fx.figure.is_some() || fx.outline.is_some() || fx.bare.is_some() {
            reads = span.clone().map(|f| times.sources(i, f)).collect::<Result<_>>()?;
        }
        let every = |g: &mut Gather, each: &mut dyn FnMut(&mut Gather, i64)| {
            for (f, also) in span.clone().zip(&reads) {
                each(g, f);
                also.iter().for_each(|f| each(g, *f));
            }
        };
        if let Some(fig) = &fx.figure {
            let mut item = figure(self, fig, fx.shot.as_deref());
            let other = fx.shot.as_ref().map(|s| (s, g.number(Item::Plate { shot: s.clone() })));
            let own: Vec<u32> = fx
                .own_points
                .iter()
                .filter_map(|p| {
                    let shot = p.shot.clone()?;
                    Some(g.number(Item::Point { key: p.key.clone(), expr: p.expr.clone(), shot }))
                })
                .collect();
            every(g, &mut |g, f| {
                if let Some(n) = item.at(g, self, f) {
                    g.add(f, n);
                }
                if let Some((s, n)) = other
                    && !self.in_force(s, f)
                {
                    g.add(f, n);
                }
                own.iter().for_each(|n| g.add(f, *n));
            });
        }
        if let Some(shot) = &fx.plate {
            let n = g.number(Item::Plate { shot: shot.clone() });
            for f in span.clone() {
                if !self.in_force(shot, f) {
                    g.add(f, n);
                }
            }
        }
        if let Some(fig) = &fx.outline {
            let mut item = figure(self, fig, None);
            every(g, &mut |g, f| {
                if let Some(n) = item.at(g, self, f) {
                    g.add(f, n);
                }
            });
        }
        if let Some(b) = &fx.bare {
            let mut item = PerShot::new(self, |shot| Item::Bare {
                shot: shot.to_owned(),
                key: b.key.clone(),
                hide: b.objects.clone(),
                own: false,
            });
            every(g, &mut |g, f| {
                if let Some(n) = item.at(g, self, f) {
                    g.add(f, n);
                }
            });
        }
        for fig in &fx.figures {
            let mut item = figure(self, fig, fx.shot.as_deref());
            for f in span.clone() {
                if let Some(n) = item.at(g, self, f) {
                    g.add(f, n);
                }
            }
        }
        if let Some(key) = &fx.own_look {
            let mut item =
                PerShot::new(self, |shot| Item::Bare { shot: shot.to_owned(), key: key.clone(), hide: Vec::new(), own: true });
            for f in span.clone() {
                if let Some(n) = item.at(g, self, f) {
                    g.add(f, n);
                }
            }
        }
        for p in &fx.own_points {
            let Some(frames) = &p.frames else { continue };
            let mut item = PerShot::new(self, |cut| Item::Point {
                key: p.key.clone(),
                expr: p.expr.clone(),
                shot: p.shot.as_deref().unwrap_or(cut).to_owned(),
            });
            for f in frames {
                if let Some(n) = item.at(g, self, *f) {
                    g.add(*f, n);
                }
            }
        }
        Ok(())
    }

    /// The shots a quad insert shows on a frame: the widened view, and beside it the shot's own on the dive's frames; or
    /// its own alone, where that is the whole opening or frame effects are drawn on its plate.
    pub fn quad_plates(&self, ins: &Insert, q: &quad::Quad, frame: i64, reads: &[FxReads]) -> Vec<String> {
        if !q.wide || plate_fx(reads, &q.shot, frame).next().is_some() {
            return vec![q.shot.clone()];
        }
        let mut out = vec![mk_base::quad::wide_name(&q.shot)];
        if q.dive_frames(ins).contains(&frame) {
            out.push(q.shot.clone());
        }
        out
    }

    /// The cut's own frames that the effects on `frames` read, as plates of the shot in the cut there, with what else is
    /// read on them: what a look at single frames draws beside them (`mk look`). A held frame is finished again by the
    /// effects before its holder, so what those read is read too.
    pub fn fx_frames(&self, frames: &[i64], reads: &[FxReads], times: &dyn FxTimes) -> Result<Layers> {
        let mut g = Gather { out: Layers::default(), numbers: HashMap::new(), want: None };
        self.read_on(frames, reads, times, usize::MAX, &mut g)?;
        Ok(g.out)
    }

    fn read_on(&self, frames: &[i64], reads: &[FxReads], times: &dyn FxTimes, before: usize, g: &mut Gather) -> Result<()> {
        let mut frames = frames.to_vec();
        frames.sort_unstable();
        frames.dedup();
        for f in frames {
            for (i, fx) in reads.iter().enumerate().filter(|(_, fx)| fx.f0 <= f && f < fx.f1 && fx.index < before) {
                for p in &fx.own_points {
                    for b in times.looks_back(i, f) {
                        g.out.frames.entry(b).or_default();
                        if let Some(shot) = p.shot.as_deref().or_else(|| self.cut_shot(b)) {
                            let n = g.number(at(&(p.key.clone(), p.expr.clone()), shot));
                            g.put(b, n);
                        }
                    }
                }
                for (b, sheet) in times.ghosts(i, f) {
                    let sheet = &reads[sheet];
                    let mut items = self.figure_reads(sheet, b);
                    if let (None, Some(cut)) = (&sheet.shot, self.cut_shot(b)) {
                        items.push(Item::Plate { shot: cut.to_owned() });
                    }
                    self.put_all(b, items, g);
                }
                for b in times.sources(i, f)? {
                    let cut = self.cut_shot(b);
                    if b == f || (cut.is_none() && fx.shot.is_none()) {
                        continue;
                    }
                    let mut items = Vec::new();
                    if let (None, Some(cut)) = (&fx.shot, cut) {
                        items.push(Item::Plate { shot: cut.to_owned() });
                    }
                    items.extend(self.figure_reads(fx, b));
                    let held = times.held(i, b);
                    let through = cut.unwrap_or_default();
                    if held {
                        for e in reads.iter().filter(|e| e.f0 <= b && b < e.f1).take_while(|e| e.index < fx.index) {
                            items.extend(e.points.iter().map(|p| at(p, through)));
                            items.extend(self.figure_reads(e, b));
                        }
                    }
                    if fx.points_before {
                        items.extend(fx.points.iter().map(|p| at(p, through)));
                    }
                    self.put_all(b, items, g);
                    if held {
                        self.read_on(&[b], reads, times, fx.index, g)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn put_all(&self, frame: i64, items: Vec<Item>, g: &mut Gather) {
        g.out.frames.entry(frame).or_default();
        for item in items {
            let n = g.number(item);
            g.put(frame, n);
        }
    }

    /// What an effect's figure is read from on a frame.
    fn figure_reads(&self, fx: &FxReads, frame: i64) -> Vec<Item> {
        let mut out = Vec::new();
        let cut = self.cut_shot(frame);
        if let (Some(fig), Some(shot)) = (&fx.figure, fx.shot.as_deref().or(cut)) {
            out.push(Item::Figure { key: fig.key.clone(), objects: fig.objects.clone(), shot: shot.to_owned() });
        }
        if let Some(shot) = &fx.shot {
            out.push(Item::Plate { shot: shot.clone() });
        }
        for p in &fx.own_points {
            if let Some(shot) = p.shot.as_deref().or(cut) {
                out.push(Item::Point { key: p.key.clone(), expr: p.expr.clone(), shot: shot.to_owned() });
            }
        }
        out
    }
}

/// The frame effects drawn on `shot`'s plate on a frame (those with `shots`).
pub(crate) fn plate_fx<'a>(reads: &'a [FxReads], shot: &'a str, frame: i64) -> impl Iterator<Item = &'a FxReads> {
    reads.iter().filter(move |fx| {
        fx.on_plates.0 <= frame && frame < fx.on_plates.1 && fx.shots.as_ref().is_some_and(|s| s.iter().any(|x| x == shot))
    })
}

/// The corners of the opening and the coverage in front of it, through the host; and what the frame effects on the
/// shot's plate read, through the shot's own camera and under keys of their own.
fn quad_items(ins: &Insert, q: &quad::Quad, frame: i64, reads: &[FxReads]) -> Vec<Item> {
    let mut out: Vec<Item> = q
        .corners
        .iter()
        .enumerate()
        .map(|(k, p)| {
            let [x, y, z] = p.map(mk_base::pyjson::float);
            Item::Point { key: format!("i{}c{k}", ins.index), expr: format!("Vector(({x}, {y}, {z}))"), shot: ins.host.clone() }
        })
        .collect();
    if !q.front.is_empty() {
        out.push(Item::Figure { key: format!("i{}f", ins.index), objects: q.front.clone(), shot: ins.host.clone() });
    }
    for fx in plate_fx(reads, &q.shot, frame) {
        let key = |k: &str| format!("{k}@{}", q.shot);
        out.extend(fx.points.iter().map(|(k, e)| Item::Point { key: key(k), expr: e.clone(), shot: q.shot.clone() }));
        let spot = fx.figures.iter().filter(|_| fx.kind == "sleeve");
        out.extend(fx.figure.iter().chain(spot).map(|fig| Item::Figure {
            key: key(&fig.key),
            objects: fig.objects.clone(),
            shot: q.shot.clone(),
        }));
    }
    out
}
