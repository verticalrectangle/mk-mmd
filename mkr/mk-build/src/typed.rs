//! A text of the scene as it draws: from its string, its font and what of it is keyed, the mesh it is at any values of its
//! keyed channels. A text object's own mesh is empty; the bake asks its [`Word`] for every frame.
//!
//! A plain text is its letters filled together (what two letters share stays open), its unlit segments behind them and a
//! glow of copies round them. A moving one (lyrics, calls, `kinetic`) goes, in this order: the letters set with the keyed
//! spacing, typed so far, filled one by one; each letter's own wobble and drip; bent round a ring; grown to a weight;
//! extruded; put on the panel; scaled, turned and shifted about its pivot, tilted in perspective; turned round its ring.
//! The outline and the strip behind it go the same way.
//!
//! Grade B: a corner lies within 1e-5 of the letters Blender made; the triangles inside a letter may be others.

pub mod face;
pub mod fill;

use face::{Face, Glyph, Letter, Set};
use fill::{Filled, fill};
use glam::{DVec2, DVec3, dvec2, dvec3};
use mk_base::text::typefx::{Kinetic, PERSP};
use mk_base::text::typeset::NumberFormat;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;
use std::sync::Arc;

/// Metres the unlit segments sit behind the lit ones.
pub const GHOST_BACK: f64 = 0.0006;
/// Metres the glow sits behind the lit shapes, before the unlit segments.
pub const HALO_BACK: f64 = 0.0003;
/// The glow's rings of copies: how many, the share of its reach, their turn.
const HALO_RINGS: [(u32, f64, f64); 3] = [(12, 1.0 / 3.0, 0.0), (16, 2.0 / 3.0, 0.13), (20, 1.0, 0.31)];
pub const HALO_COPIES: u32 = 48;
/// Copies on the ring a keyed weight grows the letters with; one more stays in the middle.
pub const WEIGHT_COPIES: usize = 12;
/// Sides of the discs that round an outline's corners.
const DISC: usize = 32;
/// The strip's corners along and across.
const STRIP: [usize; 2] = [14, 9];
/// The drip: the letters start within this many seconds, stretch with this time constant; what divides their fall's
/// pixels into ems.
pub const DRIP_SPREAD: f64 = 0.10;
const DRIP_TAU: f64 = 0.17;
const DRIP_FALL: f64 = 150.0;

macro_rules! channels {
    ($($v:ident $name:literal $rest:literal),* $(,)?) => {
        /// What of a text is keyed, on `nodes["<name>"].outputs[0].default_value` of the node group [`Word::tree`].
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
        pub enum Channel { $($v),* }

        impl Channel {
            pub const ALL: [Channel; [$($name),*].len()] = [$(Channel::$v),*];

            pub fn name(self) -> &'static str {
                [$($name),*][self as usize]
            }

            fn rest(self) -> f64 {
                [$($rest),*][self as usize]
            }
        }
    };
}
channels! {
    Pop "Pop" 1.0, SquashX "SquashX" 1.0, SquashY "SquashY" 1.0, Dx "Dx" 0.0, Dy "Dy" 0.0, DxPanel "DxPanel" 0.0,
    DyPanel "DyPanel" 0.0, Rot "Rot" 0.0, Yaw "Yaw" 0.0, Pitch "Pitch" 0.0, Tracking "Tracking" 1.0, Weight "Weight" 0.0,
    Opacity "Opacity" 1.0, Tint "Tint" 0.0, Orbit "Orbit" 0.0, WobbleAmp "WobAmp" 0.0, WobblePhase "WobPhase" 0.0,
    Drip "Drip" -1.0, Show "Show" 1.0, Reveal "Reveal" 1.0, Value "Value" 0.0,
}

impl Channel {
    /// The channel of a key of `kinetic`.
    pub fn of(key: &str) -> Option<Channel> {
        use Channel::*;
        Some(match key {
            "scale" => Pop,
            "sx" => SquashX,
            "sy" => SquashY,
            "dx" => Dx,
            "dy" => Dy,
            "dxp" => DxPanel,
            "dyp" => DyPanel,
            "rot" => Rot,
            "yaw" => Yaw,
            "pitch" => Pitch,
            "tracking" => Tracking,
            "weight" => Weight,
            "opacity" => Opacity,
            "tint" => Tint,
            _ => return None,
        })
    }
}

/// The channels' values at one moment.
#[derive(Clone, Copy, Debug)]
pub struct Values {
    of: [f64; Channel::ALL.len()],
    /// Where the object the ring follows is, on the text's own plane.
    pub track: Option<[f64; 2]>,
}

impl Values {
    pub fn get(&self, c: Channel) -> f64 {
        self.of[c as usize]
    }

    pub fn set(&mut self, c: Channel, v: f64) {
        self.of[c as usize] = v;
    }
}

/// What a text shows.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Content {
    Text(String),
    /// The channel `Value`, written this way.
    Number(NumberFormat),
}

/// The strip of paper behind a word.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Strip {
    pub size: [f64; 2],
    pub centre: [f64; 2],
    pub torn: f64,
    /// Degrees its ends lean.
    pub slant: f64,
    pub seed: i64,
    /// Metres behind the letters.
    pub back: f64,
}

/// What a moving text has beside its letters.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Moving {
    pub kinetic: Kinetic,
    /// Metres, in the text's frame.
    pub pivot: [f64; 2],
    pub panel: [f64; 2],
    /// The outline's reach (ems) and how far behind the letters it lies (metres).
    pub outline: Option<[f64; 2]>,
    pub strip: Option<Strip>,
}

/// How a text's mesh changes over its keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Moves {
    /// It never does.
    Still,
    /// Only with the string shown.
    States,
    /// Any frame may have its own.
    Moving,
}

/// What a text draws. Written and read back it draws the same, bit for bit, while the font's file is the same
/// ([`Face::path`]).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Word {
    /// Its node group: the owner of its keys.
    pub tree: String,
    pub content: Content,
    #[serde(with = "face::by_file")]
    pub face: Arc<Face>,
    pub set: Set,
    /// Metres of size 1.
    pub em: f64,
    /// Where its first baseline stands on the panel.
    pub at: [f64; 2],
    pub depth: f64,
    /// Typed letter by letter.
    pub reveal: bool,
    /// The string of the unlit segments.
    pub ghost: Option<String>,
    /// How far the glow reaches, metres.
    pub halo: Option<f64>,
    pub moving: Option<Moving>,
    /// The material of each slot: the letters', then the segments' and the glow's, or the outline's and the strip's.
    pub materials: Vec<String>,
    /// The channels it has, each with its value while it is not keyed.
    pub values: Vec<(Channel, f32)>,
}

/// A mesh in its object's space, every face flat: corners shared only by faces with one normal.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Shape {
    pub co: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    /// By slot.
    pub tris: Vec<[u32; 3]>,
    /// Slot, first triangle, how many.
    pub slots: Vec<[u32; 3]>,
    /// The letter of each corner (its place in the string), -1 on the strip.
    pub letter: Vec<i32>,
    /// The copy of its letter a weight makes: 0..12 round, 12 in the middle, -1 without one.
    pub copy: Vec<i32>,
    /// What the materials read, as they name it: `attr:mk_alpha`, `attr:mk_tint`, `uv:UVMap`; numbers a corner, the values.
    pub columns: Vec<(&'static str, usize, Vec<f32>)>,
}

/// Blender's random number of `id` (its Random Value node, 0..1): Bob Jenkins' final mix of the two.
pub fn random(seed: i64, id: i32) -> f64 {
    let start = 0xdead_beef_u32.wrapping_add((2 << 2) + 13);
    let (mut a, mut b, mut c) = (start.wrapping_add(seed as i32 as u32), start.wrapping_add(id as u32), start);
    let step = |x: &mut u32, y: u32, k: u32| *x = (*x ^ y).wrapping_sub(y.rotate_left(k));
    step(&mut c, b, 14);
    step(&mut a, c, 11);
    step(&mut b, a, 25);
    step(&mut c, b, 16);
    step(&mut a, c, 4);
    step(&mut b, a, 14);
    step(&mut c, b, 24);
    f64::from(c) / f64::from(u32::MAX)
}

/// A flat figure: corners with what they carry, triangles, the edges that bound it (it lies on their left).
#[derive(Clone, Debug, Default)]
struct Plane {
    p: Vec<DVec2>,
    letter: Vec<i32>,
    copy: Vec<i32>,
    alpha: Vec<f32>,
    uv: Vec<[f32; 2]>,
    tris: Vec<[u32; 3]>,
    rim: Vec<[u32; 2]>,
}

impl Plane {
    fn corner(&mut self, p: DVec2, letter: i32, alpha: f32) -> u32 {
        self.p.push(p);
        self.letter.push(letter);
        self.copy.push(-1);
        self.alpha.push(alpha);
        self.p.len() as u32 - 1
    }

    fn add(&mut self, f: &Filled, letter: i32, alpha: f32, at: impl Fn(DVec2) -> DVec2) {
        let base = self.p.len() as u32;
        self.p.extend(f.points.iter().map(|&p| at(p)));
        let n = self.p.len();
        self.letter.resize(n, letter);
        self.copy.resize(n, -1);
        self.alpha.resize(n, alpha);
        self.tris.extend(f.tris.iter().map(|t| t.map(|v| v + base)));
        self.rim.extend(f.rim.iter().map(|e| e.map(|v| v + base)));
    }

    /// Copies of it, each moved: `copies` answers the shift and the copy's number.
    fn repeated(&self, copies: impl Iterator<Item = (DVec2, i32)>) -> Plane {
        let mut out = Plane::default();
        for (by, number) in copies {
            let base = out.p.len() as u32;
            out.p.extend(self.p.iter().map(|&p| p + by));
            out.letter.extend_from_slice(&self.letter);
            out.copy.resize(out.p.len(), number);
            out.alpha.extend_from_slice(&self.alpha);
            out.tris.extend(self.tris.iter().map(|t| t.map(|v| v + base)));
            out.rim.extend(self.rim.iter().map(|e| e.map(|v| v + base)));
        }
        out
    }
}

/// Points round a circle, from angle `turn` on.
fn ring(n: usize, r: f64, turn: f64) -> impl Iterator<Item = DVec2> {
    (0..n).map(move |i| r * DVec2::from_angle(turn + TAU * i as f64 / n as f64))
}

impl Shape {
    fn columned(attributes: bool, uv: bool) -> Shape {
        let mut s = Shape::default();
        if attributes {
            s.columns = vec![("attr:mk_alpha", 1, Vec::new()), ("attr:mk_tint", 1, Vec::new())];
            if uv {
                s.columns.push(("uv:UVMap", 2, Vec::new()));
            }
        }
        s
    }

    fn corner(&mut self, p: DVec3, normal: DVec3, from: &Plane, i: usize, tint: f32) {
        self.co.push(p.as_vec3().to_array());
        self.normal.push(normal.as_vec3().to_array());
        self.letter.push(from.letter[i]);
        self.copy.push(from.copy[i]);
        for (k, (_, _, v)) in self.columns.iter_mut().enumerate() {
            match k {
                0 => v.push(from.alpha[i]),
                1 => v.push(tint),
                _ => v.extend(from.uv.get(i).copied().unwrap_or_default()),
            }
        }
    }

    /// Adds a figure at height `z`, or its sides from there and itself `depth` higher.
    fn raise(&mut self, f: &Plane, slot: u32, z: f64, depth: f64, tint: f32, place: &impl Fn(DVec3) -> DVec3) {
        let first = self.tris.len() as u32;
        let base = self.co.len() as u32;
        let high: Vec<DVec3> = f.p.iter().map(|p| place(p.extend(z + depth))).collect();
        let turned: f64 = f.tris.iter().map(|t| {
            let [a, b, c] = t.map(|v| high[v as usize].truncate());
            (b - a).perp_dot(c - a)
        }).sum();
        let up = DVec3::Z * if turned < 0.0 { -1.0 } else { 1.0 };
        high.iter().enumerate().for_each(|(i, &p)| self.corner(p, up, f, i, tint));
        self.tris.extend(f.tris.iter().map(|t| t.map(|v| v + base)));
        if depth > 0.0 {
            let low: Vec<DVec3> = f.p.iter().map(|p| place(p.extend(z))).collect();
            for &[a, b] in &f.rim {
                let [a, b] = [a as usize, b as usize];
                let normal = (low[a] - high[b]).cross(low[b] - high[a]).normalize_or(up);
                let at = self.co.len() as u32;
                for (p, i) in [(high[b], b), (high[a], a), (low[a], a), (low[b], b)] {
                    self.corner(p, normal, f, i, tint);
                }
                self.tris.extend([[at, at + 1, at + 2], [at, at + 2, at + 3]]);
            }
        }
        let n = self.tris.len() as u32 - first;
        if n > 0 {
            self.slots.push([slot, first, n]);
        }
    }
}

impl Word {
    pub fn has(&self, c: Channel) -> bool {
        self.values.iter().any(|v| v.0 == c)
    }

    /// The channels' values from numbers in the order of [`Word::values`].
    pub fn at(&self, numbers: &[f32]) -> Values {
        let mut v = Values { of: Channel::ALL.map(Channel::rest), track: None };
        self.values.iter().zip(numbers).for_each(|((c, _), x)| v.set(*c, f64::from(*x)));
        v
    }

    /// The values while nothing is keyed.
    pub fn unkeyed(&self) -> Values {
        let mut v = self.at(&[]);
        self.values.iter().for_each(|(c, x)| v.set(*c, f64::from(*x)));
        v
    }

    /// The object whose place the ring's centre follows: [`Values::track`].
    pub fn track(&self) -> Option<&str> {
        self.moving.as_ref()?.kinetic.orbit.as_ref()?.track.as_deref()
    }

    pub fn moves(&self) -> Moves {
        match &self.moving {
            Some(m) if self.values.iter().any(|(c, _)| *c != Channel::Show && *c != Channel::Reveal) || m.kinetic.orbit.is_some() => Moves::Moving,
            None if self.values.is_empty() => Moves::Still,
            _ => Moves::States,
        }
    }

    /// The string shown.
    pub fn string(&self, v: &Values) -> String {
        match &self.content {
            Content::Text(s) => s.clone(),
            Content::Number(f) => f.format(v.get(Channel::Value)),
        }
    }

    /// How many of `n` characters are typed.
    fn typed(&self, v: &Values, n: usize) -> usize {
        let r = v.get(Channel::Reveal);
        if !self.reveal {
            n
        } else if r > -1e-6 {
            (((r * (n as f64 - 1.0) + 1e-5).floor() + 1.0).max(0.0) as usize).min(n)
        } else {
            0
        }
    }

    /// What the mesh hangs on: two moments with one key have one shape.
    pub fn key(&self, v: &Values) -> Vec<u64> {
        if self.has(Channel::Show) && v.get(Channel::Show) <= 0.5 {
            return Vec::new();
        }
        let mut out = vec![1];
        for (c, _) in &self.values {
            match c {
                Channel::Show => {}
                Channel::Value => out.extend(self.string(v).bytes().map(u64::from)),
                Channel::Reveal => out.push(self.typed(v, self.string(v).chars().count()) as u64),
                c => out.push(v.get(*c).to_bits()),
            }
        }
        out.extend(v.track.into_iter().flatten().map(f64::to_bits));
        out
    }

    /// The mesh at these values.
    pub fn shape(&self, v: &Values) -> Shape {
        match &self.moving {
            None => self.plain(v),
            Some(_) if self.has(Channel::Show) && v.get(Channel::Show) <= 0.5 => Shape::default(),
            Some(m) => self.moved(m, v),
        }
    }

    // ---------------------------------------------------------------------------------------------- a plain text
    fn plain(&self, v: &Values) -> Shape {
        let mut out = Shape::default();
        let at = DVec2::from(self.at);
        let string = self.string(v);
        let mut letters = self.face.set(&string, &self.set);
        letters.truncate(self.typed(v, letters.len()));
        let lit = self.together(&letters);
        let place = |p: DVec3| p + at.extend(0.0);
        out.raise(&lit, 0, 0.0, self.depth, 0.0, &place);
        let mut slot = 1;
        if let Some(ghost) = &self.ghost {
            let segments = self.together(&self.face.set(ghost, &self.set));
            out.raise(&segments, slot, -GHOST_BACK, self.depth, 0.0, &place);
            slot += 1;
        }
        if let Some(reach) = self.halo {
            let copies = HALO_RINGS.into_iter().flat_map(|(n, share, turn)| ring(n as usize, share * reach, turn));
            let glow = lit.repeated(copies.map(|p| (p, -1)));
            out.raise(&glow, slot, -HALO_BACK, self.depth, 0.0, &place);
        }
        out
    }

    /// Letters filled as one figure: what two of them share stays open.
    fn together(&self, letters: &[Letter]) -> Plane {
        let mut out = Plane::default();
        let drawn: Vec<(usize, &Letter, [DVec2; 2])> = letters.iter().enumerate()
            .filter_map(|(i, l)| Some((i, l, l.glyph.bounds?.map(|p| p + l.at)))).collect();
        let mut group: Vec<usize> = (0..drawn.len()).collect();
        for i in 0..drawn.len() {
            for j in 0..i {
                let ([a, b], [c, d]) = (drawn[i].2, drawn[j].2);
                if a.cmple(d).all() && c.cmple(b).all() && group[i] != group[j] {
                    let (from, to) = (group[i].max(group[j]), group[i].min(group[j]));
                    group.iter_mut().filter(|g| **g == from).for_each(|g| *g = to);
                }
            }
        }
        for first in 0..drawn.len() {
            let mine: Vec<&(usize, &Letter, _)> = drawn.iter().zip(&group).filter(|(_, g)| **g == first).map(|(d, _)| d).collect();
            match mine[..] {
                [] => {}
                [(i, l, _)] => out.add(&l.glyph.filled, *i as i32, 1.0, |p| (p + l.at) * self.em),
                _ => {
                    let moved = |(_, l, _): &&(usize, &Letter, _)| {
                        let at = l.at;
                        l.glyph.outlines.iter().map(move |o| o.iter().map(|&p| p + at).collect::<Vec<_>>()).collect::<Vec<_>>()
                    };
                    let outlines: Vec<Vec<DVec2>> = mine.iter().flat_map(moved).collect();
                    let filled = fill(outlines.iter().map(Vec::as_slice));
                    out.add(&filled, mine[0].0 as i32, 1.0, |p| p * self.em);
                }
            }
        }
        out
    }

    // ---------------------------------------------------------------------------------------------- a moving text
    fn moved(&self, m: &Moving, v: &Values) -> Shape {
        use Channel::*;
        let k = &m.kinetic;
        let em = self.em;
        let string = self.string(v);
        let mut letters = self.face.set(&string, &Set { tracking: if self.has(Tracking) { v.get(Tracking) } else { self.set.tracking }, ..self.set });
        letters.truncate(self.typed(v, letters.len()));

        let bend = |p: DVec2| match &k.bend {
            Some(b) => {
                let (at, side) = (DVec2::from(m.pivot) - DVec2::from(self.at), b.side as f64);
                let (turn, r) = ((p.x - at.x) / b.radius, b.radius + (p.y - at.y) * side);
                at + dvec2(r * turn.sin(), (r * turn.cos() - b.radius) * side)
            }
            None => p,
        };
        let poses = self.poses(k, &letters, v);
        let opacity = v.get(Opacity);
        let alpha = |i: usize| (opacity * poses[i].fade) as f32;
        let mut flat = Plane::default();
        for (i, l) in letters.iter().enumerate() {
            flat.add(&l.glyph.filled, i as i32, alpha(i), |p| bend(poses[i].put(p * em)));
        }

        let mut out = Shape::columned(true, m.strip.is_some());
        let tint = v.get(Tint) as f32;
        let place = self.motion(m, v);
        let weight = self.has(Weight).then(|| v.get(Weight));
        match weight {
            Some(w) => {
                let round = ring(WEIGHT_COPIES, w * em, 0.0).chain([DVec2::ZERO]);
                out.raise(&flat.repeated(round.zip(0..)), 0, 0.0, self.depth, tint, &place);
            }
            None => out.raise(&flat, 0, 0.0, self.depth, tint, &place),
        }
        let mut slot = 1;
        if let Some([width, back]) = m.outline {
            let r = (weight.unwrap_or(0.0) + width) * em;
            let mut round = flat;
            for (i, l) in letters.iter().enumerate() {
                outline(&mut round, &l.glyph, r, i as i32, alpha(i), |p| bend(poses[i].put(p * em)));
            }
            out.raise(&round, slot, -back, self.depth, tint, &place);
            slot += 1;
        }
        if let Some(s) = &m.strip {
            let mut strip = strip(s, opacity as f32);
            strip.p.iter_mut().for_each(|p| *p = bend(*p));
            out.raise(&strip, slot, -s.back, 0.0, 0.0, &place);
        }
        out
    }

    /// Where the wobble and the drip have each letter.
    fn poses(&self, k: &Kinetic, letters: &[Letter], v: &Values) -> Vec<Pose> {
        use Channel::*;
        let em = self.em;
        let mut poses: Vec<Pose> = letters.iter().map(|l| Pose { at: l.at * em, ..Pose::default() }).collect();
        let middle = |l: &Letter, top: bool| {
            let [lo, hi] = l.glyph.knots;
            dvec2(0.5 * (lo.x + hi.x), if top { hi.y } else { 0.5 * (lo.y + hi.y) }) * em
        };
        if let Some(w) = &k.wobble {
            let (amp, phase) = (v.get(WobbleAmp), v.get(WobblePhase));
            for (i, (p, l)) in poses.iter_mut().zip(letters).enumerate() {
                // the tree's own 32 bits: a phase runs to many turns
                let (s, c) = f64::from((phase as f32 - i as f32 / w.wave as f32) * TAU as f32).sin_cos();
                let lift = amp * w.amount * em;
                p.about = middle(l, k.drip.is_some());
                p.turn = DVec2::from_angle(-amp * c * w.tilt.to_radians());
                p.by = dvec2(lift * c * w.sway, lift * s);
            }
        }
        if let Some(d) = &k.drip {
            let r: Vec<f64> = (0..letters.len()).map(|i| random(d.seed, i as i32)).collect();
            let (lo, hi) = r.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
            for (i, (p, l)) in poses.iter_mut().zip(letters).enumerate() {
                let late = (r[i] - lo) / (hi - lo).max(1e-6) * DRIP_SPREAD;
                let u = (v.get(Drip) - late).max(0.0);
                let s = 1.0 - (-u / DRIP_TAU).exp();
                let tall = 1.0 + s * d.stretch;
                p.about = middle(l, true);
                p.scale = dvec2(1.0 / tall.sqrt(), tall);
                p.by += dvec2((u * 9.0 + i as f64).sin() * s * 0.03 * em, -u * u * 0.5 * d.g / DRIP_FALL * em);
                let gone = ((u - 0.14 * d.life) / (0.86 * d.life)).clamp(0.0, 1.0);
                p.fade = 1.0 - gone * gone * (3.0 - 2.0 * gone);
            }
        }
        poses
    }

    /// From a point of the figure (z its height) to where the word's keys have it.
    fn motion(&self, m: &Moving, v: &Values) -> impl Fn(DVec3) -> DVec3 + use<> {
        use Channel::*;
        let (em, pivot, at) = (self.em, DVec2::from(m.pivot), DVec2::from(self.at));
        let pop = v.get(Pop);
        let scale = dvec3(pop * v.get(SquashX), pop * v.get(SquashY), pop);
        let turn = DVec2::from_angle(v.get(Rot).to_radians());
        let tilt = (self.has(Yaw) || self.has(Pitch)).then(|| {
            let (sx, cx) = (-v.get(Pitch)).to_radians().sin_cos();
            let (sy, cy) = v.get(Yaw).to_radians().sin_cos();
            (sx, cx, sy, cy, m.kinetic.persp.unwrap_or(PERSP) * em)
        });
        let shift = pivot + dvec2(v.get(Dx), v.get(Dy)) * em + dvec2(v.get(DxPanel), v.get(DyPanel)) * DVec2::from(m.panel);
        let orbit = m.kinetic.orbit.as_ref().map(|o| {
            let centre = DVec2::from(o.center);
            let to = if o.track.is_some() { v.track.map_or(DVec2::ZERO, DVec2::from) } else { centre };
            (centre, DVec2::from_angle(v.get(Orbit).to_radians()), to)
        });
        move |p| {
            let p = (p + (at - pivot).extend(0.0)) * scale;
            let mut q = turn.rotate(p.truncate());
            if let Some((sx, cx, sy, cy, far)) = tilt {
                // turned about x, then about y
                let (y, z) = (q.y * cx - p.z * sx, q.y * sx + p.z * cx);
                let (x, z) = (q.x * cy + z * sy, z * cy - q.x * sy);
                q = dvec2(x, y) * (far / (far - z).max(0.1 * far));
            }
            q += shift;
            if let Some((centre, turn, to)) = orbit {
                q = turn.rotate(q - centre) + to;
            }
            q.extend(p.z)
        }
    }
}

/// One letter's own move: scaled and turned about a point of it, then shifted.
#[derive(Clone, Copy, Debug)]
struct Pose {
    at: DVec2,
    about: DVec2,
    scale: DVec2,
    turn: DVec2,
    by: DVec2,
    fade: f64,
}

impl Default for Pose {
    fn default() -> Pose {
        Pose { at: DVec2::ZERO, about: DVec2::ZERO, scale: DVec2::ONE, turn: DVec2::X, by: DVec2::ZERO, fade: 1.0 }
    }
}

impl Pose {
    /// A point of the letter (metres from its pen) in the string.
    fn put(&self, p: DVec2) -> DVec2 {
        self.at + self.about + self.turn.rotate((p - self.about) * self.scale) + self.by
    }
}

/// Adds the ground a round pen of radius `r` covers along a letter's rim: a band either side of every edge, one along every
/// line of edges that closes the wedges where it turns a little, a disc where it turns more or ends.
fn outline(out: &mut Plane, glyph: &Glyph, r: f64, letter: i32, alpha: f32, at: impl Fn(DVec2) -> DVec2) {
    let f = &glyph.filled;
    let p: Vec<DVec2> = f.points.iter().map(|&p| at(p)).collect();
    let across = |out: &mut Plane, p: DVec2, along: DVec2| {
        let side = along.perp() * r;
        [p - side, p, p + side].map(|q| out.corner(q, letter, alpha))
    };
    let band = |out: &mut Plane, a: [u32; 3], b: [u32; 3]| {
        for k in 0..2 {
            out.tris.extend([[a[k], b[k], b[k + 1]], [a[k], b[k + 1], a[k + 1]]]);
        }
        out.rim.extend([[a[0], b[0]], [b[2], a[2]]]);
    };
    let along = |a: u32, b: u32| (p[b as usize] - p[a as usize]).normalize_or_zero();
    for &[a, b] in &f.rim {
        let to = along(a, b);
        let ends = [a, b].map(|v| across(out, p[v as usize], to));
        band(out, ends[0], ends[1]);
        out.rim.extend([[ends[0][1], ends[0][0]], [ends[0][2], ends[0][1]], [ends[1][0], ends[1][1]], [ends[1][1], ends[1][2]]]);
    }
    let gentle = (TAU / DISC as f64).cos();
    let mut corners: Vec<u32> = Vec::new();
    for (closed, lines) in [true, false].into_iter().zip(f.lines()) {
        for line in lines {
            let n = line.len();
            let step = |i: usize| along(line[i % n], line[(i + 1) % n]);
            let rows: Vec<[u32; 3]> = (0..n).map(|i| {
                let (before, after) = match (closed, i) {
                    (true, _) => (step(i + n - 1), step(i)),
                    (false, 0) => (step(0), step(0)),
                    (false, i) if i + 1 == n => (step(i - 1), step(i - 1)),
                    (false, _) => (step(i - 1), step(i)),
                };
                if (!closed && (i == 0 || i + 1 == n)) || before.dot(after) <= gentle {
                    corners.push(line[i]);
                }
                across(out, p[line[i] as usize], (before + after).normalize_or(after))
            }).collect();
            (0..n - usize::from(!closed)).for_each(|i| band(out, rows[i], rows[(i + 1) % n]));
        }
    }
    for c in corners {
        let c = p[c as usize];
        let round: Vec<u32> = ring(DISC, r, 0.0).map(|q| out.corner(c + q, letter, alpha)).collect();
        let c = out.corner(c, letter, alpha);
        for i in 0..DISC {
            let (a, b) = (round[i], round[(i + 1) % DISC]);
            out.tris.push([c, a, b]);
            out.rim.push([a, b]);
        }
    }
}

/// The strip of paper: a grid whose two short ends are torn (every other corner of the end columns moved) and lean.
fn strip(s: &Strip, alpha: f32) -> Plane {
    let [nx, ny] = STRIP;
    let [w, h] = s.size;
    let lean = s.slant.to_radians().tan();
    let mut out = Plane::default();
    for ix in 0..nx {
        for iy in 0..ny {
            let (u, v) = (ix as f64 / (nx - 1) as f64, iy as f64 / (ny - 1) as f64);
            let (x, y) = ((u - 0.5) * w, (v - 0.5) * h);
            let (left, odd) = (ix == 0, iy % 2 == 1);
            let mut dx = y * lean;
            if (left && odd) || (ix == nx - 1 && !odd) {
                let id = iy as i32 + if left { 100 } else { 0 };
                let pull = (0.4 + 0.6 * random(s.seed, id)) * s.torn * h;
                dx += if left { -pull } else { pull };
            }
            out.corner(dvec2(x + dx, y) + DVec2::from(s.centre), -1, alpha);
            out.uv.push([u as f32, v as f32]);
        }
    }
    for ix in 0..nx - 1 {
        for iy in 0..ny - 1 {
            let [a, b] = [ix, ix + 1].map(|x| (x * ny + iy) as u32);
            out.tris.extend([[a, b, b + 1], [a, b + 1, a + 1]]);
        }
    }
    out
}
