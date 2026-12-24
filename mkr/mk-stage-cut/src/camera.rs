//! One output's camera of a shot: its table read once, its path worked out frame by frame from what it reads of the scene
//! (its targets, what it rides), and its keys. The path is computed apart from the scene, so every camera of the cut is
//! made at once. Grade A up to the path's own 64-bit arithmetic, B after.

use anyhow::{Result, anyhow, bail, ensure};
use glam::DVec3;
use mk_base::pyjson::{Repr, from_toml};
use mk_base::rng::Rng;
use mk_base::table::{number, truthy, vector};
use mk_base::xf::{Axis, Matrix4, Quaternion, Track as Facing, Vector3};
use mk_base::{exact, np};
use mk_build::fisheye;
use mk_build::perform::lowpass;
use mk_build::shotspec::{self, Follow};
use mk_ctx::{CameraReads, Ctx, Target};
use mk_film::cut::{CutPlan, quad};
use mk_scene::{ObjectId, Request, Sample, Scene, Then};
use rayon::prelude::*;
use serde_json::Value as Json;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use toml::{Table, Value};

pub const SENSOR: f64 = 36.0;

/// A camera made again ([`crate::shots::replay`]) reads a target or a mount on a frame the shots stage did not read it on.
#[derive(Debug)]
pub struct Missing(pub String);

impl std::fmt::Display for Missing {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Missing {}

// ------------------------------------------------------------------------------------------------ what a camera reads
/// The targets and mounts of a cut's cameras, each once.
#[derive(Default)]
pub struct Wanted {
    keys: HashMap<String, usize>,
    refs: Vec<(String, Json)>,
    mounts: Vec<String>,
}

impl Wanted {
    fn target(&mut self, v: &Value) -> Result<usize> {
        let key = shotspec::ref_key(v)?;
        Ok(*self.keys.entry(key.clone()).or_insert_with(|| {
            self.refs.push((key, from_toml(v)));
            self.refs.len() - 1
        }))
    }

    fn mount(&mut self, name: &str) -> usize {
        self.mounts.iter().position(|m| m == name).unwrap_or_else(|| {
            self.mounts.push(name.to_owned());
            self.mounts.len() - 1
        })
    }
}

/// The readings of one thing: on every frame of the walk, on single frames, or why there are none.
enum Track<'a, T> {
    Walk(Vec<T>),
    Kept(Option<&'a BTreeMap<i64, T>>),
    Failed(String),
}

/// What the cameras read of the scene: a walk of it, or the readings an earlier build kept.
pub struct Reads<'a> {
    wanted: Wanted,
    points: Vec<Track<'a, Vector3>>,
    mounts: Vec<Track<'a, Matrix4>>,
    /// The walk's: the scene's first frame and how many there are, and the frame it ended on (its last row).
    start: i64,
    frames: usize,
    last: Option<i64>,
    /// Readings on frames outside the walk.
    outside: HashMap<(usize, i64), Vector3>,
    /// A bit for each frame each point, then each mount, was read on.
    seen: Vec<AtomicU64>,
}

/// The object a camera (or a light) rides.
pub fn mount(ctx: &Ctx, name: &str) -> Result<ObjectId> {
    let of = ctx.props.get(name).map(|p| p.root).or_else(|| ctx.sets.get(name).map(|s| s.root));
    of.or_else(|| ctx.sc.find(name)).ok_or_else(|| anyhow!("shot mount {}: no prop, set or object of that name", name.repr()))
}

/// What the walk evaluates beside what a target reads: a member's armature beside her root, a prop's root beside the
/// object a use point rides.
fn beside(ctx: &Ctx, v: &Json, req: &mut Request) {
    let member = |name: &str, req: &mut Request| {
        if let Some(m) = ctx.cast.get(name) {
            req.world(m.root).world(m.arm);
        }
    };
    match v {
        Json::Object(t) => {
            if let Some(name) = t.get("cast").and_then(Json::as_str) {
                member(name, req);
            } else if let Some(p) = t.get("path").and_then(Json::as_str)
                && let Some(s) = ctx.sets.get(p.split(':').next().unwrap_or(p))
            {
                req.world(s.root);
            }
        }
        Json::String(s) => match s.strip_prefix("cast:") {
            Some(rest) => member(rest.split('.').next().unwrap_or(rest), req),
            None => {
                if let Some(p) = ctx.props.get(s.split(':').next().unwrap_or(s)) {
                    req.world(p.root);
                }
            }
        },
        _ => {}
    }
}

impl<'a> Reads<'a> {
    /// The scene walked over every frame, once for every camera; it stands as the walk left it on `last`, the frame the
    /// cameras read last. Answers the walk's request too.
    pub fn walk(ctx: &mut Ctx, wanted: Wanted, last: Option<i64>, outside: &[(usize, i64)]) -> Result<(Reads<'a>, Request)> {
        let mut req = Request::new();
        let mounts: Vec<Result<ObjectId>> = wanted.mounts.iter().map(|m| mount(ctx, m)).collect();
        mounts.iter().flatten().for_each(|m| {
            req.world(*m);
        });
        let targets: Vec<Result<Target>> = wanted.refs.iter().map(|(_, v)| Target::read(ctx, v)).collect();
        for ((_, v), t) in wanted.refs.iter().zip(&targets) {
            beside(ctx, v, &mut req);
            if let Ok(t) = t {
                t.ask(&mut req);
            }
        }
        let mut frames = ctx.frames();
        if let Some(l) = last {
            frames.retain(|f| *f != l as f64);
            frames.push(l as f64);
        }
        let got = if req.is_empty() { None } else { Some(ctx.sc.sample(&req, &frames, Then::Last)?) };
        let mut reads = Reads {
            start: ctx.start,
            frames: frames.len(),
            last,
            outside: HashMap::new(),
            seen: (0..(wanted.refs.len() + wanted.mounts.len()) * frames.len().div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
            points: Vec::new(),
            mounts: Vec::new(),
            wanted,
        };
        for &(i, f) in outside {
            if reads.row(f).is_none()
                && let Ok(t) = &targets[i]
            {
                let mut one = Request::new();
                t.ask(&mut one);
                if one.is_empty() {
                    continue;
                }
                reads.outside.insert((i, f), t.points(&ctx.sc.sample(&one, &[f as f64], Then::Back)?)?[0]);
            }
        }
        let n = frames.len();
        let points = |t: Result<Target>| -> Track<'a, Vector3> {
            match (t, &got) {
                (Ok(Target::Fixed(p)), _) => Track::Walk(vec![p; n]),
                (Ok(t), Some(g)) => t.points(g).map_or_else(|e| Track::Failed(format!("{e:#}")), Track::Walk),
                (Ok(_), None) => Track::Failed("nothing of the scene was read".into()),
                (Err(e), _) => Track::Failed(format!("{e:#}")),
            }
        };
        let world = |m: Result<ObjectId>, got: Option<&Sample>| match (m, got) {
            (Ok(m), Some(g)) => g.matrix_world(m).map_or_else(|e| Track::Failed(format!("{e:#}")), |w| Track::Walk(w.to_vec())),
            (Ok(_), None) => Track::Failed("nothing of the scene was read".into()),
            (Err(e), _) => Track::Failed(format!("{e:#}")),
        };
        reads.points = targets.into_par_iter().map(points).collect();
        reads.mounts = mounts.into_iter().map(|m| world(m, got.as_ref())).collect();
        Ok((reads, req))
    }

    /// The readings an earlier build kept.
    pub fn kept(wanted: Wanted, kept: &'a CameraReads) -> Reads<'a> {
        Reads {
            points: wanted.refs.iter().map(|(k, _)| Track::Kept(kept.points.get(k))).collect(),
            mounts: wanted.mounts.iter().map(|m| Track::Kept(kept.mounts.get(m))).collect(),
            wanted,
            start: 0,
            frames: 0,
            last: None,
            outside: HashMap::new(),
            seen: Vec::new(),
        }
    }

    fn row(&self, f: i64) -> Option<usize> {
        match self.last {
            Some(l) if f == l => Some(self.frames - 1),
            l => {
                // the last frame's own place is closed up when it lies among the others
                let i = f - self.start - i64::from(l.is_some_and(|l| l >= self.start && f > l));
                let n = self.frames - usize::from(l.is_some());
                (f >= self.start && i < n as i64).then_some(i as usize)
            }
        }
    }

    fn see(&self, i: usize, row: usize) {
        self.seen[i * self.frames.div_ceil(64) + row / 64].fetch_or(1 << (row % 64), Ordering::Relaxed);
    }

    fn point(&self, i: usize, f: i64) -> Result<Vector3> {
        match &self.points[i] {
            Track::Walk(p) => match self.row(f) {
                Some(r) => {
                    self.see(i, r);
                    Ok(p[r])
                }
                None => Ok(self.outside.get(&(i, f)).copied().unwrap_or(p[0])),
            },
            Track::Kept(k) => {
                let at = k.and_then(|k| k.get(&f)).copied();
                at.ok_or_else(|| Missing(format!("target {} on frame {f}", self.wanted.refs[i].0)).into())
            }
            Track::Failed(e) => bail!("{e}"),
        }
    }

    fn mount(&self, i: usize, f: i64) -> Result<Matrix4> {
        match &self.mounts[i] {
            Track::Walk(m) => {
                let r = self.row(f).ok_or_else(|| anyhow!("mount {} on frame {f}", self.wanted.mounts[i].repr()))?;
                self.see(self.points.len() + i, r);
                Ok(m[r])
            }
            Track::Kept(k) => {
                let at = k.and_then(|k| k.get(&f)).copied();
                at.ok_or_else(|| Missing(format!("mount {} on frame {f}", self.wanted.mounts[i].repr())).into())
            }
            Track::Failed(e) => bail!("{e}"),
        }
    }

    /// Whether the thing was read, and on every frame of the scene.
    fn read(&self, i: usize, scene: usize) -> (bool, bool) {
        let words = self.frames.div_ceil(64);
        let bits: u32 = self.seen[i * words..(i + 1) * words].iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum();
        (bits > 0, bits as usize >= scene)
    }

    /// What to keep for a camera made again: everything a camera read, on every frame (a shot's frames may move), and
    /// whether that is more than the cameras themselves read.
    pub fn keep(&self, end: i64) -> (CameraReads, bool) {
        let scene = (end - self.start + 1) as usize;
        let (np, nm) = (self.points.len(), self.mounts.len());
        let states: Vec<(bool, bool)> = (0..np + nm).map(|i| self.read(i, scene)).collect();
        fn rows<T: Copy>(r: &Reads, v: &[T], end: i64) -> BTreeMap<i64, T> {
            let mut out: Vec<(i64, T)> = (r.start..=end).filter_map(|f| Some((f, v[r.row(f)?]))).collect();
            if let Some(l) = r.last.filter(|l| *l < r.start || *l > end) {
                out.push((l, v[r.frames - 1]));
            }
            out.into_iter().collect()
        }
        let points: Vec<(String, BTreeMap<i64, Vector3>)> = (0..np)
            .into_par_iter()
            .filter(|&i| states[i].0)
            .filter_map(|i| {
                let Track::Walk(p) = &self.points[i] else { return None };
                let mut at = rows(self, p, end);
                at.extend(self.outside.iter().filter(|(k, _)| k.0 == i).map(|(k, v)| (k.1, *v)));
                Some((self.wanted.refs[i].0.clone(), at))
            })
            .collect();
        let mounts = (0..nm).filter(|i| states[np + i].0).filter_map(|i| {
            let Track::Walk(m) = &self.mounts[i] else { return None };
            Some((self.wanted.mounts[i].clone(), rows(self, m, end)))
        });
        let refs = (0..np).filter(|&i| states[i].0).map(|i| self.wanted.refs[i].clone()).collect();
        let more = states.iter().any(|(read, all)| *read && !all);
        (CameraReads { points: points.into_iter().collect(), mounts: mounts.collect(), refs }, more)
    }
}

// ------------------------------------------------------------------------------------------------ its table
/// A place or an aim as a shot's table gives it.
#[derive(Clone, Copy, Debug)]
enum At {
    /// A fixed point: of the mount's frame for the camera's place, of the world for its aim. It moves with a follow.
    Point(Vector3),
    /// A target: it moves by itself.
    Target(usize),
}

impl At {
    fn fixed(self) -> f64 {
        if matches!(self, At::Point(_)) { 1.0 } else { 0.0 }
    }
}

/// A move's key: what it does not give is the shot's own.
struct Key {
    t: f64,
    at: At,
    look: Option<At>,
    lens: Option<f64>,
    roll: f64,
    shift: [f64; 2],
}

enum Solve {
    Lens,
    Distance,
    Dolly,
}

struct Framing {
    subject: Vec<At>,
    fill: f64,
    solve: Solve,
}

struct Focus {
    on: At,
    fstop: f64,
    offset: f64,
}

/// One output's camera of a shot, read from its tables.
pub struct Spec {
    /// Of the camera and its data: `<shot>@<output>`.
    pub name: String,
    pub output: String,
    size: [f64; 2],
    mount: Option<usize>,
    at: At,
    look: Option<At>,
    lens: f64,
    roll: f64,
    shift: [f64; 2],
    /// Its keys shift the lens: keyed, not set.
    shifts: bool,
    keys: Vec<Key>,
    lag: f64,
    shake: f64,
    follow: Option<(Follow, At)>,
    frame: Option<Framing>,
    focus: Option<Focus>,
    pub fisheye: Option<fisheye::Spec>,
}

fn point(v: &Value) -> Option<Vector3> {
    vector::<3>(v, "").ok().map(Vector3::from)
}

fn shift_pair(v: &Value, what: &str) -> Result<[f64; 2]> {
    vector::<2>(v, "").map_err(|_| anyhow!("{what} = {}: expected [x, y] (fractions of the larger image side)", v.repr()))
}

impl Spec {
    /// `sp`: the shot's table with the output's laid over it.
    pub fn read(sp: &Table, shot: &str, output: &str, size: [u32; 2], wanted: &mut Wanted) -> Result<Spec> {
        let who = format!("shot {} ({output})", shot.repr());
        let num = |t: &Table, k: &str| t.get(k).map(|v| number(v, format_args!("{who} {k}"))).transpose();
        let place = |v: &Value, wanted: &mut Wanted| match v {
            Value::Table(_) => wanted.target(v).map(At::Target),
            v => point(v).map(At::Point).ok_or_else(|| anyhow!("{who}: at = {}: expected [x, y, z] or a target table", v.repr())),
        };
        let aim = |v: &Value, wanted: &mut Wanted| match point(v) {
            Some(p) => Ok(At::Point(p)),
            None => wanted.target(v).map(At::Target),
        };
        let mount = sp.get("mount").filter(|m| truthy(m));
        let mount = mount.map(|m| m.as_str().ok_or_else(|| anyhow!("{who}: mount = {}: expected a name", m.repr()))).transpose()?;
        let mount = mount.map(|m| wanted.mount(m));
        let at = sp.get("at").map_or(Ok(At::Point(Vector3::ZERO)), |v| place(v, wanted))?;
        let look = sp.get("look").map(|v| aim(v, wanted)).transpose()?;
        let roll = num(sp, "roll")?.unwrap_or(0.0);
        let shift = sp.get("shift").map_or(Ok([0.0; 2]), |v| shift_pair(v, &format!("{who} shift")))?;
        let mut keys = Vec::new();
        let mut shifts = false;
        for k in sp.get("keys").and_then(Value::as_array).into_iter().flatten() {
            let Value::Table(k) = k else { bail!("{who}: keys: {}: expected a table {{t, at, look, lens, roll, shift}}", k.repr()) };
            shifts |= k.contains_key("shift");
            keys.push(Key {
                t: num(k, "t")?.ok_or_else(|| anyhow!("{who}: a key without `t` (clip seconds)"))?,
                at: k.get("at").map_or(Ok(at), |v| place(v, wanted))?,
                look: k.get("look").map(|v| aim(v, wanted)).transpose()?.or(look),
                lens: num(k, "lens")?,
                roll: num(k, "roll")?.unwrap_or(roll),
                shift: k.get("shift").map_or(Ok(shift), |v| shift_pair(v, &format!("{who} keys[].shift")))?,
            });
        }
        keys.sort_by(|a, b| a.t.total_cmp(&b.t));
        let follow = shotspec::follow_spec(sp, &who)?.map(|f| Ok::<_, anyhow::Error>((aim(&f.target, wanted)?, f))).transpose()?;
        let frame = match sp.get("frame").filter(|f| truthy(f)) {
            None => None,
            Some(f) => {
                let Value::Table(f) = f else { bail!("{who}: frame = {}: expected a table", f.repr()) };
                let Some(subject) = f.get("subject") else {
                    bail!("{who}: `frame` needs a `subject` (a target or a list of targets)");
                };
                let several = subject.as_array().filter(|a| a.is_empty() || point(subject).is_none());
                let subject = match several {
                    Some(l) => l.iter().map(|v| aim(v, wanted)).collect::<Result<Vec<_>>>()?,
                    None => vec![aim(subject, wanted)?],
                };
                ensure!(!subject.is_empty(), "{who}: `frame` needs a `subject` (a target or a list of targets)");
                let solve = match f.get("solve").and_then(Value::as_str) {
                    Some("distance") => Solve::Distance,
                    Some("dolly") => Solve::Dolly,
                    _ => Solve::Lens,
                };
                Some(Framing { subject, fill: num(f, "fill")?.unwrap_or(0.45), solve })
            }
        };
        let focus = match sp.get("dof").filter(|d| truthy(d)) {
            None => None,
            Some(d) => {
                let Value::Table(d) = d else { bail!("{who}: dof = {}: expected a table", d.repr()) };
                let on = d.get("focus").ok_or_else(|| anyhow!("{who}: `dof` needs a `focus` (a target)"))?;
                Some(Focus { on: aim(on, wanted)?, fstop: num(d, "fstop")?.unwrap_or(2.8), offset: num(d, "offset")?.unwrap_or(0.0) })
            }
        };
        Ok(Spec {
            name: format!("{shot}@{output}"),
            output: output.to_owned(),
            size: size.map(f64::from),
            mount,
            at,
            look,
            lens: num(sp, "lens")?.unwrap_or(35.0),
            roll,
            shift,
            shifts,
            keys,
            lag: num(sp, "lag")?.unwrap_or(0.0),
            shake: num(sp, "shake")?.unwrap_or(0.0),
            follow: follow.map(|(at, f)| (f, at)),
            frame,
            focus,
            fisheye: shotspec::fisheye_spec(sp, &who)?,
        })
    }
}

// ------------------------------------------------------------------------------------------------ its path
/// The frames a shot's cameras are keyed on, and those of them that are the shot's own (its framing looks at those).
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub first: i64,
    pub last: i64,
    pub own: Option<(i64, i64)>,
    /// The frame the shot starts on: what a follow without a `from` measures from.
    pub from: i64,
}

impl Span {
    /// Every 12th part of the shot's own frames: where the framing measures.
    fn measured(&self) -> impl Iterator<Item = i64> + Clone {
        let (a, b) = self.own.unwrap_or((1, 0));
        (a..=b).step_by(((b - a + 1).max(0) as usize / 12).max(1))
    }
}

/// Metres a camera moved: the follow's farthest, the dolly's nearest and farthest.
#[derive(Clone, Copy, Debug, Default)]
pub struct Moves {
    pub follow: Option<f64>,
    pub dolly: Option<[f64; 2]>,
}

/// A camera's keys, one row a frame.
pub struct Shoot {
    pos: [Vec<f64>; 3],
    turn: [Vec<f64>; 4],
    lens: Vec<f64>,
    shift: Option<[Vec<f64>; 2]>,
    focus: Option<Vec<f64>>,
    pub moves: Moves,
}

fn wide(v: Vector3) -> DVec3 {
    v.into()
}

fn length(v: DVec3) -> f64 {
    exact::norm(&v.to_array())
}

fn cols<const N: usize>(rows: &[[f64; N]]) -> [Vec<f64>; N] {
    std::array::from_fn(|c| rows.iter().map(|r| r[c]).collect())
}

/// zlib's: the seed of a shake.
fn crc32(text: &str) -> u32 {
    !text.bytes().fold(!0u32, |c, b| (0..8).fold(c ^ u32::from(b), |c, _| (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg())))
}

impl Spec {
    /// The frame outside its own that a follow measures from, and what it follows.
    pub fn outside(&self, span: &Span, frame: impl Fn(f64) -> i64) -> Option<(usize, i64)> {
        let (f, on) = self.follow.as_ref()?;
        let from = f.from.map_or(span.from, frame);
        match on {
            At::Target(i) if from < span.first || from > span.last => Some((*i, from)),
            _ => None,
        }
    }

    /// The frame it reads last: its keys', a follow's start outside them, its framing's, its focus's.
    pub fn last_read(&self, span: &Span, frame: impl Fn(f64) -> i64) -> i64 {
        let mut last = span.last;
        if let Some((f, _)) = &self.follow {
            let from = f.from.map_or(span.from, frame);
            if from < span.first || from > span.last {
                last = from;
            }
        }
        if self.frame.is_some() {
            last = span.measured().last().unwrap_or(last);
        }
        if self.focus.is_some() { span.last } else { last }
    }

    /// Its keys on every frame of `span`. `shot`: its shot, for the quad inserts it dives into.
    pub fn shoot(&self, reads: &Reads, span: &Span, plan: &CutPlan, shot: &str) -> Result<Shoot> {
        let n = (span.last - span.first + 1) as usize;
        let see = |a: At, f: i64| match a {
            At::Point(p) => Ok(p),
            At::Target(i) => reads.point(i, f),
        };
        let (mut pos, mut aim) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut lens, mut roll, mut shift) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        // the share of the place and of the aim that is a fixed point: it moves with a follow
        let (mut tied_pos, mut tied_aim) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut mounts = Vec::new();
        for f in span.first..=span.last {
            let t = (f as f64 - plan.frame0 as f64) / plan.fps;
            let m = self.mount.map_or(Ok(Matrix4::IDENTITY), |i| reads.mount(i, f))?;
            let place = |a: At| match a {
                At::Point(p) => Ok(m * p),
                At::Target(i) => reads.point(i, f),
            };
            let (p, tied, look);
            if let (Some(first), Some(last)) = (self.keys.first(), self.keys.last()) {
                let k1 = self.keys.iter().find(|k| k.t >= t).unwrap_or(last);
                let k0 = self.keys.iter().rev().find(|k| k.t <= t).unwrap_or(first);
                let u = if std::ptr::eq(k0, k1) { 0.0 } else { smooth((t - k0.t) / (k1.t - k0.t).max(1e-6)) };
                let mix = |a: f64, b: f64| a * (1.0 - u) + b * u;
                p = place(k0.at)?.lerp(place(k1.at)?, u as f32);
                tied = (1.0 - u) * k0.at.fixed() + u * k1.at.fixed();
                look = if u < 0.5 { k0.look } else { k1.look };
                lens.push(mix(k0.lens.unwrap_or(self.lens), k1.lens.unwrap_or(self.lens)));
                roll.push(mix(k0.roll, k1.roll));
                shift.push([mix(k0.shift[0], k1.shift[0]), mix(k0.shift[1], k1.shift[1])]);
            } else {
                (p, tied, look) = (place(self.at)?, self.at.fixed(), self.look);
                lens.push(self.lens);
                roll.push(self.roll);
            }
            let (a, tied_look) = match look {
                // straight ahead of where it stands
                None => (p + m.to_3x3() * Vector3::new(0.0, -1.0, 0.0) * 10.0f64, tied),
                Some(l) => (see(l, f)?, l.fixed()),
            };
            pos.push(wide(p));
            aim.push(wide(a));
            tied_pos.push(tied);
            tied_aim.push(tied_look);
            if self.lag > 0.0 {
                mounts.push(m);
            }
        }
        if self.lag > 0.0 {
            // felt in the mount's frame: a camera in a car lags the subject, not the road
            for (a, m) in aim.iter_mut().zip(&mounts) {
                let back = m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?;
                *a = wide(back * Vector3::from(*a));
            }
            lowpass(&mut aim, self.lag * plan.fps);
            for (a, m) in aim.iter_mut().zip(&mounts) {
                *a = wide(*m * Vector3::from(*a));
            }
        }
        let mut moves = Moves::default();
        if let Some((fol, on)) = &self.follow {
            // after the aim's lag: a pure translation, so the camera never turns
            let from = fol.from.map_or(span.from, |t| mk_film::cut::frame_of(t, plan.fps, plan.frame0));
            let start = wide(see(*on, from)?);
            let mut by = Vec::with_capacity(n);
            for f in span.first..=span.last {
                let d = wide(see(*on, f)?) - start;
                let mut s = DVec3::ZERO;
                fol.axes.iter().for_each(|&x| s[x] = d[x]);
                by.push(s);
            }
            lowpass(&mut by, fol.lag * plan.fps);
            for (i, s) in by.iter().enumerate() {
                pos[i] += *s * tied_pos[i];
                aim[i] += *s * tied_aim[i];
            }
            moves.follow = Some(np::py_round(by.iter().fold(0.0, |m, s| s.abs().max_element().max(m)), 3));
        }
        if let Some(fr) = &self.frame {
            self.fit(fr, span, reads, &mut pos, &aim, &mut lens, &mut moves)?;
        }
        let frames: Vec<i64> = (span.first..=span.last).collect();
        let mut path = quad::Path { frames: &frames, pos: &mut pos, aim: &mut aim, lens: &lens, roll: &mut roll };
        quad::dive(&plan.inserts, shot, self.size, &mut path)?;

        let shaken = (self.shake != 0.0).then(|| {
            let r = Rng::new(crc32(&self.name)).normals(0.0, 1.0, 3 * n);
            let mut j: Vec<DVec3> = r.chunks_exact(3).map(DVec3::from_slice).collect();
            lowpass(&mut j, 6.0);
            j.iter_mut().for_each(|j| *j = *j * self.shake.to_radians() * 2.5);
            j
        });
        let (back, up) = (Facing { axis: Axis::Z, negative: true }, Axis::Y);
        let about = |i: usize, a: f64| Quaternion::from_axis_angle(Vector3::from(std::array::from_fn::<f32, 3, _>(|k| f32::from(u8::from(k == i)))), f64::from(a as f32));
        let mut turn = Vec::with_capacity(n);
        for i in 0..n {
            let ahead = Vector3::from(aim[i]) - Vector3::from(pos[i]);
            let mut q = ahead.to_track_quat(back, up)? * about(2, roll[i].to_radians());
            if let Some(j) = &shaken {
                q = q * about(0, j[i].x) * about(1, j[i].y) * about(2, j[i].z * 0.5);
            }
            turn.push(q.to_f64());
        }
        mk_ctx::keys::continuous(&mut turn);
        let focus = match &self.focus {
            None => None,
            Some(d) => {
                let away = |(p, f): (&DVec3, &i64)| Ok(((see(d.on, *f)? - Vector3::from(*p)).length() - d.offset).max(0.05));
                Some(pos.iter().zip(&frames).map(away).collect::<Result<_>>()?)
            }
        };
        let rows: Vec<[f64; 3]> = pos.iter().map(|p| p.to_array()).collect();
        Ok(Shoot { pos: cols(&rows), turn: cols(&turn), lens, shift: self.shifts.then(|| cols(&shift)), focus, moves })
    }

    /// The automatic framing: the subject's height fills `fill` of the frame, by the lens, by one distance or, against a
    /// keyed lens, by the distance on every frame.
    #[allow(clippy::too_many_arguments)]
    fn fit(&self, fr: &Framing, span: &Span, reads: &Reads, pos: &mut [DVec3], aim: &[DVec3], lens: &mut [f64], moves: &mut Moves) -> Result<()> {
        let subject = |f: i64| -> Result<Vec<[f64; 3]>> {
            fr.subject.iter().map(|a| Ok(match a { At::Point(p) => p.to_f64(), At::Target(i) => reads.point(*i, f)?.to_f64() })).collect()
        };
        let (mut seen, mut tall) = (Vec::new(), Vec::new());
        for f in span.measured() {
            let p = subject(f)?;
            let d = length(DVec3::from(np::mean_rows(&p)) - pos[(f - span.first) as usize]);
            let (lo, hi) = p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| (lo.min(p[2]), hi.max(p[2])));
            let high = (hi - lo).max(0.25) + 0.15; // at least a head's height, with headroom
            seen.push(high / d);
            tall.push(high);
        }
        ensure!(!seen.is_empty(), "shot camera {}: none of the shot's frames are in the scene", self.name.repr());
        let angle = np::median(&seen);
        let [w, h] = self.size;
        let half = SENSOR / 2.0 * (h / w.max(h)); // the picture's half-height on the sensor
        let full = fr.fill * 2.0 * half;
        match fr.solve {
            Solve::Lens => lens.fill(full / angle),
            Solve::Distance => {
                let scale = angle / (full / np::mean(lens));
                pos.iter_mut().zip(aim).for_each(|(p, a)| *p = *a + (*p - *a) * scale);
            }
            Solve::Dolly => {
                let tall = np::median(&tall);
                let (mut near, mut far) = (f64::INFINITY, 0.0f64);
                for (i, f) in (span.first..=span.last).enumerate() {
                    let middle = DVec3::from(np::mean_rows(&subject(f)?));
                    let scale = (tall / length(middle - pos[i])) / (full / lens[i]);
                    pos[i] = aim[i] + (pos[i] - aim[i]) * scale;
                    let d = length(middle - pos[i]);
                    (near, far) = (near.min(d), far.max(d));
                }
                moves.dolly = Some([near, far].map(|d| np::py_round(d, 3)));
            }
        }
        Ok(())
    }

    /// The camera in the scene, without its keys; answers the object, its data and a fisheye's lens (mm).
    pub fn make(&self, sc: &mut Scene, collection: mk_scene::CollectionId) -> Result<(ObjectId, mk_scene::CameraId, Option<f64>)> {
        let cam = sc.make_camera(&self.name, Some(collection), None)?;
        let Some(mk_scene::Data::Camera(data)) = sc.data(cam) else { bail!("camera {}: no camera data", self.name.repr()) };
        sc.set_rotation_mode(cam, "QUATERNION");
        let set = |bag: &mut mk_scene::Bag, name: &str, v: f64| bag.set(name, Scene::clamped("camera", name, v));
        let bag = &mut sc.edit(data).props.0;
        bag.set("sensor_fit", "AUTO");
        set(bag, "sensor_width", SENSOR);
        set(bag, "clip_start", 0.02);
        set(bag, "clip_end", 5000.0);
        let mut lens = None;
        if let Some(fe) = &self.fisheye {
            let s = fe.settings(self.size, SENSOR);
            let (kind, polynomial) = s.panorama();
            bag.set("type", "PANO");
            bag.set("panorama_type", kind);
            set(bag, "fisheye_lens", s.f);
            set(bag, "fisheye_fov", s.field);
            for (i, k) in polynomial.into_iter().flatten().enumerate() {
                set(bag, &format!("fisheye_polynomial_k{i}"), k);
            }
            lens = Some(np::py_round(f64::from(s.f as f32), 4));
        }
        if !self.shifts {
            set(bag, "shift_x", self.shift[0]);
            set(bag, "shift_y", self.shift[1]);
        }
        if let Some(d) = &self.focus
            && let Some(mk_scene::Val::Map(dof)) = bag.get_mut("dof")
        {
            dof.set("use_dof", true);
            dof.set("aperture_fstop", f64::from(d.fstop as f32));
        }
        Ok((cam, data, lens))
    }

    /// The curves to write: (on the data, path, index, values).
    pub fn curves<'s>(&self, s: &'s Shoot) -> impl Iterator<Item = (bool, &'static str, i32, &'s [f64])> {
        let on = |path: &'static str, v: &'s [Vec<f64>]| v.iter().zip(0..).map(move |(v, i)| (false, path, i, &v[..]));
        let lens = self.fisheye.is_none().then_some((true, "lens", 0, &s.lens[..])); // a fisheye's is its own, never keyed
        let shift = s.shift.iter().flat_map(|[x, y]| [(true, "shift_x", 0, &x[..]), (true, "shift_y", 0, &y[..])]);
        let focus = s.focus.iter().map(|d| (true, "dof.focus_distance", 0, &d[..]));
        on("location", &s.pos).chain(on("rotation_quaternion", &s.turn)).chain(lens).chain(shift).chain(focus)
    }
}

/// 0 .. 1 eased at both ends.
fn smooth(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}
