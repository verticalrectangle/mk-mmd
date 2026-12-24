//! Marionettes (docs/design.md: Marionettes): a cast member hung on threads from a wooden control cross (the
//! `library:marionette` prop) and moved from outside, late and loose. `[perform.<cast>] marionette` keys the cross and her
//! body; the build's `marionette` stage draws the threads from where the cross and her body are once everything is keyed
//! (after `stepped`, so they step with her).
//!
//! Frames and signs. Everything here is in the member's own frame: x her left, y behind her, z up, metres; angles in
//! radians unless a key says degrees. The cross's `rock` turns its front end down (about +x: she is pulled into a bow),
//! its `tilt` its left end down (about +y), its `turn` it toward her left (about +z). Her channels ([`Body`]) add to
//! perform's own.
//!
//! The model. Each part a thread holds ([`Part`]) is pulled toward where its thread wants it while the thread is taut and
//! hangs by its own weight when it is slack (a thread cannot push); it gets there late, through a damped spring of its own
//! period ([`follow`]): the body's weight on the head and back threads (0.34 s, a little bounce), the shoulders under the
//! cross (0.45 s) and the hips under the shoulders (0.55 s, so they swing on after it), the chest's turn after the
//! cross's, the head a beat behind its chest and swinging past it, a knee under the leg bar (0.28 s) with its shin
//! swinging under it (0.4 s: the foot trails, lands forward and skids back). A cut thread lets its part go (`cuts`): a
//! hand drops off what it played and swings on its arm into a hang ([`hang_path`]), the head drops chin to chest until she
//! takes it back (`own`), the knees give and she catches her weight, and the last cuts leave her on her own feet while the
//! cross is thrown aside (`throw`).
//!
//! The threads ([`sag`], [`dangle`], [`cut_upper`], [`cut_lower`]): straight when taut, a parabola sagging under gravity to
//! its own length when slack; before `from` they hang under the falling cross and land on her; a cut one parts at `at` (0
//! the cross, 1 her): the piece on the cross is yanked up through it and out above within [`YANK`] s, the piece on her
//! falls limp over her toward its [`Part::drape`] side and slides off onto the floor.
//!
//! [`check`]: the table. [`world`]: she lies, floats, is flown, falls, lands. [`free`]: seated, snipped, set free.
//! [`tails`]: threads free at one end. [`prop`]: the control's geometry and card.
//!
//! Frames and choices grade A; positions and angles within 1e-9 of the Python.

pub mod arm;
pub mod check;
pub mod free;
pub mod prop;
pub mod tails;
pub mod ropes;
pub mod threads;
pub mod world;

pub use check::normalize;

use crate::maths::{Eased, Keys, eased_keys, smoothstep};
use glam::DVec3;
use mk_base::np;
use serde::Serialize;
use std::f64::consts::PI;

/// What a thread holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum Part {
    #[serde(rename = "head")]
    Head,
    #[serde(rename = "back")]
    Back,
    #[serde(rename = "wrist_L")]
    WristL,
    #[serde(rename = "wrist_R")]
    WristR,
    #[serde(rename = "knee_L")]
    KneeL,
    #[serde(rename = "knee_R")]
    KneeR,
}

pub const PARTS: [Part; 6] = [Part::Head, Part::Back, Part::WristL, Part::WristR, Part::KneeL, Part::KneeR];

impl Part {
    pub fn name(self) -> &'static str {
        ["head", "back", "wrist_L", "wrist_R", "knee_L", "knee_R"][self as usize]
    }

    pub fn of(name: &str) -> Option<Part> {
        PARTS.into_iter().find(|p| p.name() == name)
    }

    pub fn wrist(s: Side) -> Part {
        [Part::WristL, Part::WristR][s as usize]
    }

    pub fn knee(s: Side) -> Part {
        [Part::KneeL, Part::KneeR][s as usize]
    }

    /// The way a piece cut off its thread falls over her.
    pub fn drape(self) -> DVec3 {
        let [x, y, z] = match self {
            Part::Head => [0.0, 0.5, -1.0],
            Part::Back => [0.0, 0.6, -1.0],
            Part::WristL => [0.3, -0.2, -1.0],
            Part::WristR => [-0.3, -0.2, -1.0],
            Part::KneeL => [0.1, -0.5, -1.0],
            Part::KneeR => [-0.1, -0.5, -1.0],
        };
        DVec3::new(x, y, z)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
pub enum Side {
    L,
    R,
}

pub const SIDES: [Side; 2] = [Side::L, Side::R];

impl Side {
    pub fn parse(s: &str) -> Option<Side> {
        match s {
            "L" => Some(Side::L),
            "R" => Some(Side::R),
            _ => None,
        }
    }

    fn of(v: &toml::Value) -> Option<Side> {
        v.as_str().and_then(Side::parse)
    }

    pub fn other(self) -> Side {
        SIDES[1 - self as usize]
    }

    /// + on her left.
    pub fn sign(self) -> f64 {
        [1.0, -1.0][self as usize]
    }
}

/// From her head bone to her crown (m, her frame), where the head thread is tied.
pub const CROWN: [f64; 3] = [0.0, 0.0, 0.175];
/// The cross falls from this high before it is caught over her (m).
const DROP_HEIGHT: f64 = 2.6;
/// The falling threads' ends land on her parts over this before `from` (s).
pub const ATTACH: f64 = 0.08;
/// Up, held and back down (s).
type Beat = [f64; 3];
/// The jerk that pulls the threads taut.
pub const SNAP: Beat = [0.05, 0.03, 0.22];
/// The leg bar's lift of a knee; it sets off [`KNEE_LEAD`] before the beat.
const KNEE_PULL: Beat = [0.09, 0.08, 0.18];
/// So the knee is up on the beat (the bar's lift plus the knee's lag).
const KNEE_LEAD: f64 = 0.18;
/// A hop's quick lift of the cross.
const HOP: Beat = [0.08, 0.05, 0.28];
pub const GRAVITY: f64 = 9.81;
/// Hips to shoulders, for the chest's lean between them (m).
const TORSO: f64 = 0.45;

/// Period (s) and damping of a part's spring.
pub type Spring = (f64, f64);
pub const BODY: Spring = (0.34, 0.45);
const SHOULDER: Spring = (0.45, 0.32);
const HIPS: Spring = (0.55, 0.25);
const CHEST: Spring = (0.40, 0.35);
const HEAD: Spring = (0.70, 0.22);
/// The head's spring hears the chest this late (s): it lolls a beat behind.
const HEAD_DELAY: f64 = 0.12;
const KNEE: Spring = (0.28, 0.50);
const SHIN: Spring = (0.40, 0.30);
const GUITAR: Spring = (0.35, 0.35);
/// A head whose thread is cut falls so (chin to chest, a small bounce: the hair stays on her).
pub const DROP: Spring = (0.50, 0.42);
/// Knees whose threads are cut give so, and she catches herself.
pub const GIVE: Spring = (0.30, 0.50);
/// A cut hand's pendulum on its arm.
pub const SWING: Spring = (0.60, 0.16);
/// Chin to chest (degrees).
const HEAD_DROP: f64 = 38.0;
/// A held head droops this much on its thread (degrees).
pub const HEAD_HELD: f64 = 4.0;
/// The snap jerks the head up (degrees),
const SNAP_NOD: f64 = -9.0;
/// and the guitar's neck (degrees),
const SNAP_NECK: f64 = 4.0;
/// and twitches the knees (m).
const SNAP_KNEE: f64 = 0.03;
/// A cut piece on the cross is out above it in this time (s).
pub const YANK: f64 = 0.25;
/// A cut piece on her swings down over her in this time (s).
pub const FALL: f64 = 0.30;
/// This long after the cut it slides off her and drops (s).
pub const SLIDE: f64 = 0.40;
/// A cut hand's hang from where it was, her frame: lower and in front of what it played (m).
pub const HANG: [f64; 3] = [-0.03, -0.08, -0.2];
/// A thread let go by a slack pays out over this (s; her parts fall with it).
pub const LET: f64 = 0.12;
/// A thread is drawn tight in this (s).
pub const TAKE: f64 = 0.06;
/// Her weight coming onto her feet: she sinks late, a little bounce.
const SAG: Spring = (0.55, 0.35);
/// Her knees bend so far under it (m).
pub const SAG_DIP: f64 = 0.11;
/// Her chest slumps forward (degrees),
const SAG_LEAN: f64 = 13.0;
/// and a little to her left (degrees).
const SAG_TILT: f64 = 4.0;
/// A thread let go is paid out this much more than she needs (m): it hangs in a curve.
pub const SLACK_GIVE: f64 = 0.25;
/// A hand let go, left and right: its hang from where it played (m, her frame; the fretting hand in to her side).
pub const SLACK_HANG: [[f64; 3]; 2] = [[-0.12, 0.1, -0.3], [-0.03, -0.04, -0.2]];
/// A hand drawn up goes back onto what it plays over this (s).
pub const SLACK_BACK: f64 = 0.3;

// ------------------------------------------------------------------------------------------------------- the plan
/// A number, or keys over time.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Over {
    Fixed(f64),
    Keys(Keys),
}

impl Over {
    /// Its value at each time, keys eased.
    pub fn eased(&self, ts: &[f64]) -> Vec<f64> {
        match self {
            Over::Fixed(x) => vec![*x; ts.len()],
            Over::Keys(k) => eased_keys(ts, k),
        }
    }
}

/// Threads cut at one time.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Cut {
    pub t: f64,
    pub threads: Vec<Part>,
    /// where along the thread, 0 the cross, 1 her
    pub at: f64,
    /// m her knees give as a knee thread goes
    pub give: f64,
    /// the share she catches of it
    pub catch: f64,
    /// a cut hand's hang from where it was
    pub hang: [f64; 3],
    /// from when to when she takes her part back herself
    #[serde(skip_serializing_if = "Option::is_none")]
    pub own: Option<(f64, f64)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub back: Option<(f64, f64)>,
    /// her own snip: every thread at once, at the bundle in her fist
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub snip: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Throw {
    pub t: f64,
    /// m/s
    pub v: [f64; 3],
    /// degrees a second
    pub spin: f64,
}

/// Threads let go from above, and drawn tight again.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Slack {
    pub t: f64,
    #[serde(serialize_with = "by_part")]
    pub up: Vec<(Part, f64)>,
    pub give: f64,
    #[serde(serialize_with = "by_side")]
    pub hang: [[f64; 3]; 2],
    /// whether her hands drop off what they play
    pub drop: bool,
    pub sink: f64,
    pub curl: f64,
    /// the threads are seen let go all at once ON this (she may be falling already)
    pub seen: Option<f64>,
}

fn by_part<S: serde::Serializer>(v: &[(Part, f64)], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map(v.iter().map(|(p, t)| (p.name(), t)))
}

pub(crate) fn by_side<S: serde::Serializer, T: Serialize>(v: &[T; 2], s: S) -> Result<S::Ok, S::Error> {
    s.collect_map([("L", &v[0]), ("R", &v[1])])
}

impl Slack {
    /// When the part's thread is drawn tight again, for one this slack lets go.
    pub fn up_of(&self, part: Part) -> Option<f64> {
        self.up.iter().find(|u| u.0 == part).map(|u| u.1)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Wind {
    /// m/s, world
    Fixed([f64; 3]),
    /// as `[sim.<cast>] wind`'s
    Table(toml::Table),
}

/// Threads tied to her at one end; no `wind` or `gravity`: the member's own `[sim.<cast>]` ones.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Tails {
    pub length: Option<f64>,
    pub wind: Option<Wind>,
    pub gravity: Option<Over>,
    pub drag: f64,
    pub settle: f64,
    pub seed: i64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Float {
    pub from: f64,
    pub to: f64,
    pub bob: f64,
    pub period: f64,
    pub dips: Vec<f64>,
    pub dip: f64,
    pub ease: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Kicks {
    pub from: f64,
    pub to: f64,
    pub period: f64,
    pub height: f64,
    pub first: Side,
    pub wander: f64,
    pub seed: i64,
}

/// Where her wrists are held while she lies on her back; `Guitar`: her hands stay on the guitar she wears and her threads
/// ride her wrists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Arms {
    #[default]
    Shoulders,
    Chest,
    Guitar,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Reach {
    pub from: f64,
    pub to: f64,
    /// a target of the build
    pub at: toml::Value,
    pub ease: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Swim {
    pub from: f64,
    pub to: f64,
    pub period: f64,
    pub stroke: f64,
    pub kick: f64,
    pub first: Side,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Release {
    pub t: f64,
    /// degrees she turns heels over head
    pub tumble: f64,
    /// degrees a second the control turns
    pub spin: f64,
    /// m/s
    pub terminal: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Land {
    pub t: f64,
    /// a target of the build
    pub at: toml::Value,
    pub give: f64,
    pub radius: f64,
    pub clatter: f64,
    pub speed: f64,
    pub approach: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Yank {
    pub t: f64,
    pub v: [f64; 3],
    pub at: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Knot {
    pub t: f64,
    pub swing: f64,
    #[serde(rename = "loop")]
    pub loop_s: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Seat {
    pub at: String,
    pub knees: f64,
    pub close: f64,
    pub part: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Gather {
    pub t: f64,
    pub dur: f64,
    pub side: Side,
    pub at: [f64; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Scissors {
    pub t: f64,
    pub dur: f64,
    pub side: Side,
    pub prop: String,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Snip {
    pub t: f64,
    #[serde(rename = "let")]
    pub let_go: f64,
    pub away: [f64; 3],
    pub drop: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Ascend {
    pub t: f64,
    pub height: f64,
    pub by: f64,
    pub stop: Option<f64>,
    pub turn: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Haul {
    pub t: f64,
    pub to: f64,
    pub tugs: Vec<f64>,
    pub at: [f64; 3],
    /// s from her let go to the knot
    pub fall: f64,
    pub drop: f64,
    pub speed: f64,
    pub face: f64,
    pub jolt: f64,
}

/// What moves her in the world.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct World {
    /// her root is keyed
    pub on: bool,
    pub lie: Keys,
    pub float: Option<Float>,
    pub kicks: Option<Kicks>,
    pub arms: Arms,
    pub reach: Vec<Reach>,
    pub swim: Option<Swim>,
    pub release: Option<Release>,
    pub land: Option<Land>,
    pub yank: Option<Yank>,
    pub knot: Option<Knot>,
    /// she is seated and set free
    pub free: bool,
    /// the clip's length when it loops
    #[serde(rename = "loop")]
    pub loop_s: Option<f64>,
    pub seat: Option<Seat>,
    pub gather: Option<Gather>,
    pub scissors: Option<Scissors>,
    pub snip: Option<Snip>,
    pub ascend: Option<Ascend>,
    pub haul: Option<Haul>,
    /// when her arms are crossed
    pub crossed: Keys,
}

/// A marionette's plan ([`normalize`]).
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Plan {
    pub prop: String,
    pub guitar: Option<String>,
    /// whether a control holds her at all
    pub control: bool,
    /// the threads land on her and pull taut (s; infinite without a control)
    pub from: f64,
    pub drop: f64,
    pub height: f64,
    pub lift: f64,
    pub hang: f64,
    pub lag: f64,
    pub over: Over,
    pub tails: Option<Tails>,
    pub crown: [f64; 3],
    pub rock: Keys,
    pub tilt: Keys,
    pub turn: Keys,
    pub sway: Keys,
    pub raise: Keys,
    pub width: Keys,
    /// hops at their top on t, their height
    pub hops: Vec<(f64, f64)>,
    /// hops that land on t, their height
    pub landings: Vec<(f64, f64)>,
    pub knees: Vec<(f64, Side, f64)>,
    pub cuts: Vec<Cut>,
    pub throw: Option<Throw>,
    pub world: World,
    pub slack: Vec<Slack>,
    /// the threads the control has (all of them unless the prop says otherwise)
    #[serde(skip)]
    pub parts: Vec<Part>,
}

impl Plan {
    /// The clip second her threads are whole and on her again (infinite: never).
    pub fn knot_time(&self) -> f64 {
        self.world.knot.as_ref().map_or(f64::INFINITY, |k| k.t)
    }

    /// The clip second the part's thread is cut (infinite: never).
    pub fn cut_time(&self, part: Part) -> f64 {
        self.cuts.iter().find(|c| c.threads.contains(&part)).map_or(f64::INFINITY, |c| c.t)
    }
}

// --------------------------------------------------------------------------------------------------------- curves
/// `f` of each index.
pub(crate) fn each<T>(n: usize, f: impl FnMut(usize) -> T) -> Vec<T> {
    (0..n).map(f).collect()
}

fn largest(x: &[f64]) -> f64 {
    x.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// 0 -> 1 over `up` s from `t0` (smoothstep), held `hold` s, back to 0 over `down` s.
#[inline]
pub fn pulse(t: f64, t0: f64, [up, hold, down]: [f64; 3]) -> f64 {
    smoothstep((t - t0) / up.max(1e-4)) * (1.0 - smoothstep((t - t0 - up - hold) / down.max(1e-4)))
}

/// 1 from `t0` on.
#[inline]
pub fn step(t: f64, t0: f64) -> f64 {
    (t >= t0) as u8 as f64
}

/// The step springs are integrated on (s).
pub const GRID: f64 = 1.0 / 240.0;

/// The times [`follow`] and the falls integrate over: from the first of `ts` past the last, [`GRID`] apart.
pub(crate) fn grid(ts: &[f64]) -> Vec<f64> {
    np::arange(ts[0], ts[ts.len() - 1] + GRID, GRID)
}

/// `numpy.interp(at, xs, ys)` for ascending places: one walk along both.
pub(crate) fn resampled(at: &[f64], xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let last = xs.len() - 1;
    let mut j = 0;
    at.iter()
        .map(|&x| {
            while j < last && xs[j + 1] <= x {
                j += 1;
            }
            if x <= xs[0] && j == 0 {
                ys[0]
            } else if j >= last {
                ys[last]
            } else {
                (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]) * (x - xs[j]) + ys[j]
            }
        })
        .collect()
}

/// A damped spring following `target` (at the ascending times `ts`): x'' = w^2 (g - x) - 2 zeta w x', w = 2 pi / (period *
/// lag), from rest on the first sample, integrated on a 240th of a second (semi-implicit Euler). The lag and the swing past
/// of a part hung on a thread.
pub fn follow(ts: &[f64], target: &[f64], (period, zeta): Spring, lag: f64) -> Vec<f64> {
    if ts.len() < 2 {
        return target.to_vec();
    }
    let w = 2.0 * PI / (period * lag);
    let at = grid(ts);
    let mut x = resampled(&at, ts, target);
    let (a, b) = (GRID * w * w, GRID * 2.0 * zeta * w);
    let (mut p, mut v) = (x[0], 0.0);
    for g in &mut x {
        v += a * (*g - p) - b * v;
        p += GRID * v;
        *g = p;
    }
    resampled(ts, &at, &x)
}

/// [`follow`] of a point, each axis on its own.
pub fn follow_points(ts: &[f64], target: &[DVec3], spring: Spring, lag: f64) -> Vec<DVec3> {
    let axis = |k: usize| follow(ts, &target.iter().map(|p| p[k]).collect::<Vec<_>>(), spring, lag);
    let (x, (y, z)) = rayon::join(|| axis(0), || rayon::join(|| axis(1), || axis(2)));
    each(ts.len(), |i| DVec3::new(x[i], y[i], z[i]))
}

/// `x` heard `dt` s late (held at its first value before).
pub fn delayed(ts: &[f64], x: &[f64], dt: f64) -> Vec<f64> {
    resampled(&ts.iter().map(|t| t - dt).collect::<Vec<_>>(), ts, x)
}

/// A hop from a stand is in the air this long (s); one after a landing takes off [`HOP_RECOVER`] after it.
const HOP_FLIGHT: f64 = 0.36;
const HOP_RECOVER: f64 = 0.06;

/// Hops that land on their times (`landings`: time, height).
pub struct Hopping {
    /// m over the floor
    pub rise: Vec<f64>,
    /// m into the knees
    pub dip: Vec<f64>,
    /// m the bars are jerked up ahead of it: the hand moves first
    pub lead: Vec<f64>,
}

/// Each hop is a parabola `height` high that leaves the floor [`HOP_RECOVER`] after the landing before it (or
/// [`HOP_FLIGHT`] before its own, from a stand: a brace in the knees first) and comes down on t into the knees (a third of
/// its height, back up in 0.14 s).
pub fn landing_hops(ts: &[f64], landings: &[(f64, f64)]) -> Hopping {
    let n = ts.len();
    let mut out = Hopping { rise: vec![0.0; n], dip: vec![0.0; n], lead: vec![0.0; n] };
    let mut prev = f64::NEG_INFINITY;
    for &(t, h) in landings {
        let stand = t - prev > HOP_FLIGHT + HOP_RECOVER + 0.25;
        let t0 = if stand { t - HOP_FLIGHT } else { prev + HOP_RECOVER };
        let span = (t - t0).max(0.1);
        for (i, &s) in ts.iter().enumerate() {
            let u = (s - t0) / span;
            if u > 0.0 && u < 1.0 {
                out.rise[i] = out.rise[i].max(4.0 * h * u * (1.0 - u));
            }
            out.dip[i] += h / 3.0 * pulse(s, t, [0.05, 0.0, 0.14]);
            if stand {
                out.dip[i] += 0.2 * h * pulse(s, t0 - 0.14, [0.1, 0.0, 0.04]);
            }
            out.lead[i] += 1.2 * h * pulse(s, t0 - 0.07, [0.07, 0.03, (span - 0.1).max(0.08)]);
        }
        prev = t;
    }
    out
}

/// 1 while the part's thread holds it (from `from` to its cut, and again once it is knotted on), else 0.
pub fn held(ts: &[f64], p: &Plan, part: Part) -> Vec<f64> {
    let (cut, knot) = (p.cut_time(part), p.knot_time());
    ts.iter().map(|&t| ((t >= p.from && t < cut) || t >= knot) as u8 as f64).collect()
}

/// How far the part's thread is let go by `slack` (1: paid out, it holds nothing; 0: taut): it pays out over [`LET`] from
/// the slack's `t` and is drawn tight over the [`TAKE`] s up to its `up`.
pub fn slack_curve(ts: &[f64], p: &Plan, part: Part) -> Vec<f64> {
    let let_go: Vec<(f64, f64)> = p.slack.iter().filter_map(|e| Some((e.t, e.up_of(part)?))).collect();
    let one = |t: f64, (t0, up): (f64, f64)| smoothstep((t - t0) / LET) * (1.0 - smoothstep((t - up + TAKE) / TAKE));
    ts.iter().map(|&t| let_go.iter().fold(0.0, |s: f64, e| s.max(one(t, *e)))).collect()
}

/// How far the part's thread is drawn let go: [`slack_curve`], but a slack with `seen` shows its thread paid out all at
/// once ON `seen` (taut on every frame before it, while she may already be falling from `t`): a paper puppet's thread holds
/// a pose, it does not pay out between her steps.
pub fn slack_drawn(ts: &[f64], p: &Plan, part: Part) -> Vec<f64> {
    let one = |t: f64, e: &Slack| {
        let up = e.up_of(part)?;
        let gone = e.seen.map_or_else(|| smoothstep((t - e.t) / LET), |seen| step(t, seen));
        Some(gone * (1.0 - smoothstep((t - up + TAKE) / TAKE)))
    };
    ts.iter().map(|&t| p.slack.iter().filter_map(|e| one(t, e)).fold(0.0, f64::max)).collect()
}

/// Metres her weight sinks her when it comes off the threads: the `sink` of the slack in force (from its `t` on; the first
/// one's before it), [`SAG_DIP`] without one.
pub fn slack_sink(t: f64, p: &Plan) -> f64 {
    let first = p.slack.first().map_or(SAG_DIP, |e| e.sink);
    p.slack.iter().rev().find(|e| t >= e.t).map_or(first, |e| e.sink)
}

/// The jerk of the part's thread drawn tight after a slack: a pulse to 1 on each of its `up`s.
pub fn slack_snaps(ts: &[f64], p: &Plan, part: Part) -> Vec<f64> {
    let ups: Vec<f64> = p.slack.iter().filter_map(|e| e.up_of(part)).collect();
    ts.iter().map(|&t| ups.iter().fold(0.0, |s, up| s + pulse(t, up - SNAP[0], SNAP))).collect()
}

// ------------------------------------------------------------------------------------------------------ the cross
/// The hand bar's end rises this far ahead of a raised hand (s): the hand follows the bar.
pub const BAR_LEAD: f64 = 0.1;
/// The most a hand bar's end rises over where the cross holds it (m): the control hangs 0.9 to 2.4 m over her crown, out of
/// the picture; 0.8 more stays in the flies.
pub const BAR_CAP: f64 = 0.8;
/// A thread slack by less than this is not seen (m); the bar is left where the cross holds it.
const BAR_TOL: f64 = 0.005;

/// How far each end of the hand bar rises so that a wrist thread never goes slack because her keyed wrist rose (a puppeteer
/// raises a hand by raising its end of the bar). `a` the wrist threads' eyes on the bar as the cross holds them (left,
/// right), `b` her wrists, both in the world, `length` the threads' lengths. At most `cap`: the rise that makes |a + rise z
/// - b| = L wherever the wrist came closer than that, taken `lead` s early (the larger of now and then, so the thread is
/// never slack) and held on her steps (the frames where her wrists change: the bar steps with her). A thread let go or cut
/// gets none: it is slack on purpose.
pub fn bar_raise(
    ts: &[f64],
    p: &Plan,
    a: &[[DVec3; 2]],
    b: &[[DVec3; 2]],
    length: [f64; 2],
    lead: f64,
    cap: f64,
) -> Vec<[f64; 2]> {
    let n = ts.len();
    let pulls = SIDES.map(|s| {
        let (on, off) = (held(ts, p, Part::wrist(s)), slack_curve(ts, p, Part::wrist(s)));
        each(n, |i| on[i] * (1.0 - off[i]) > 0.5)
    });
    let mut need = each(n, |i| {
        std::array::from_fn(|j| {
            let (a, b, l) = (a[i][j], b[i][j], length[j]);
            let h2 = (a - b).truncate().length_squared();
            let up = b.z + (l * l - h2).max(0.0).sqrt() - a.z;
            if h2 < l * l && up > BAR_TOL && pulls[j][i] { up } else { 0.0 }
        })
    });
    if n > 1 {
        // ahead of the hand: the larger of now and `lead` on
        let dt = np::median(&ts.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
        let k = np::rint(lead / dt.max(1e-6)).max(0.0) as usize;
        let ahead: Vec<[f64; 2]> = each(n, |i| {
            need[i..(i + k + 1).min(n)].iter().fold([0.0; 2], |m: [f64; 2], x| [m[0].max(x[0]), m[1].max(x[1])])
        });
        // her steps: where her wrists change; each as its first frame sees it
        let mut start = 0;
        need = each(n, |i| {
            let far = |j: usize| (b[i][j] - b[i.max(1) - 1][j]).abs().max_element() > 1e-7;
            if far(0) || far(1) {
                start = i;
            }
            ahead[start]
        });
    }
    need.iter_mut().flatten().for_each(|x| *x = x.min(cap));
    need
}

/// The cross over the clip, relative to its home over her head (her frame), and the leg bar (held in the other hand,
/// falling in with the cross).
#[derive(Clone, Debug, Default, Serialize)]
pub struct Cross {
    pub pos: Vec<DVec3>,
    /// rad
    pub rock: Vec<f64>,
    pub tilt: Vec<f64>,
    pub turn: Vec<f64>,
    /// its height over home that pulls her: raise, hops and the snap, not the fall in
    pub lift: Vec<f64>,
    /// sideways
    pub sway: Vec<f64>,
    /// the fall in from above, caught
    pub fall: Vec<f64>,
    pub leg_pos: Vec<DVec3>,
    /// rad, its left end up +
    pub leg_roll: Vec<f64>,
    /// how far each knee's anchor rises
    #[serde(serialize_with = "by_side")]
    pub knee: [Vec<f64>; 2],
    /// from the moment it starts to fall in
    pub shown: Vec<bool>,
}

/// The cross's plan. `half_leg`: half the leg bar (m). After a `throw` the cross flies off on a ballistic arc, spinning.
pub fn cross_plan(ts: &[f64], p: &Plan, half_leg: f64) -> Cross {
    let t0 = p.from;
    let (ta, tl) = (t0 - p.drop, t0 - ATTACH);
    let hops = landing_hops(ts, &p.landings);
    let raise = Eased::new(&p.raise);
    let [rock, tilt, turn, sway] = [&p.rock, &p.tilt, &p.turn, &p.sway].map(|k| Eased::new(k));
    let mut out = Cross::default();
    for (i, &t) in ts.iter().enumerate() {
        let u = ((t - ta) / (tl - ta).max(1e-3)).clamp(0.0, 1.0);
        let after = (t - tl).max(0.0);
        let mut fall = DROP_HEIGHT * (1.0 - u * u);
        if t > tl {
            // caught: a dip
            fall -= 0.035 * (-after / 0.12).exp() * (2.0 * PI * after / 0.3).sin();
        }
        let mut lift = p.lift * 1.2 * pulse(t, t0 - SNAP[0], SNAP) + raise.at(t);
        for (at, h) in &p.hops {
            // she is up on the beat: late, swinging past it
            lift += h * pulse(t, at - HOP[0] - 0.06, HOP);
        }
        let sway = sway.at(t);
        let mut knee = [0.0f64; 2];
        for &(at, side, h) in &p.knees {
            let k = &mut knee[side as usize];
            *k = k.max(h * pulse(t, at - KNEE_LEAD, KNEE_PULL));
        }
        // the bar goes up by half and rolls the rest
        let roll = |k: f64| (k / (2.0 * half_leg)).clamp(-1.0, 1.0).asin();
        let mut pos = DVec3::new(sway, 0.0, fall + lift + hops.lead[i]);
        let mut leg = DVec3::new(0.6 * sway, 0.0, fall + lift + 0.5 * (knee[0] + knee[1]) + hops.lead[i]);
        let (mut rock, mut tilt) = (rock.at(t).to_radians(), tilt.at(t).to_radians());
        if let Some(th) = p.throw.filter(|th| t >= th.t) {
            let tau = t - th.t;
            let fly = tau * DVec3::from(th.v) - DVec3::Z * (0.5 * tau * tau * GRAVITY);
            pos += fly;
            leg += fly * 0.8;
            tilt += th.spin.to_radians() * tau * if th.v[0] < 0.0 { -1.0 } else { 1.0 };
            rock += (0.35 * th.spin).to_radians() * tau;
        }
        out.pos.push(pos);
        out.leg_pos.push(leg);
        out.rock.push(rock);
        out.tilt.push(tilt);
        out.turn.push(turn.at(t).to_radians());
        out.lift.push(lift);
        out.sway.push(sway);
        out.fall.push(fall);
        out.leg_roll.push(roll(knee[0]) - roll(knee[1]));
        out.knee[0].push(knee[0]);
        out.knee[1].push(knee[1]);
        out.shown.push(t >= ta - 1e-6);
    }
    out
}

// ------------------------------------------------------------------------------------------------------- her body
/// A leg's lengths (m): `foot` from the ankle to the toes' tip.
#[derive(Clone, Copy, Debug)]
pub struct Leg {
    pub thigh: f64,
    pub shin: f64,
    pub foot: f64,
}

/// What a body's plan came to.
#[derive(Clone, Debug, Default, Serialize)]
pub struct BodyReport {
    pub rise_mm: f64,
    pub sway_mm: f64,
    #[serde(serialize_with = "by_side")]
    pub knee_mm: [f64; 2],
    /// m her weight sinks at the most under a slack (mm)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sag_mm: Option<f64>,
    /// When threads are cut, and which.
    pub cuts: Vec<(f64, Vec<Part>)>,
}

/// Her channels, on every frame: each adds to perform's own.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Body {
    /// forward
    pub lean: Vec<f64>,
    /// toward her left
    pub tilt: Vec<f64>,
    pub turn: Vec<f64>,
    pub head_tilt: Vec<f64>,
    /// down
    pub head_nod: Vec<f64>,
    pub head_turn: Vec<f64>,
    /// the whole body, feet too
    pub rise: Vec<f64>,
    /// the hips, the feet planted
    pub side: Vec<f64>,
    pub behind: Vec<f64>,
    /// the hips down, the knees bend
    pub dip: Vec<f64>,
    /// the part of it the cuts make
    pub cut_dip: Vec<f64>,
    /// the ankles' offsets
    #[serde(serialize_with = "by_side")]
    pub feet: [Vec<DVec3>; 2],
    /// the toes' pitch, down +
    #[serde(serialize_with = "by_side")]
    pub point: [Vec<f64>; 2],
    /// m the leg bar lifts each knee
    #[serde(serialize_with = "by_side")]
    pub knee: [Vec<f64>; 2],
    /// the worn guitar's turn about its face normal, + its neck up
    pub guitar: Vec<f64>,
    pub report: BodyReport,
}

/// Her channels from the cross's plan. `stand`: how much she stands on her feet on the floor, 0..1 on every frame (`None`:
/// all the time); the knees give at a cut only so.
pub fn body_plan(ts: &[f64], p: &Plan, cross: &Cross, legs: &[Leg; 2], stand: Option<&[f64]>) -> Body {
    let n = ts.len();
    let (lag, t0) = (p.lag, p.from);
    let stands = |i: usize| stand.map_or(1.0, |s| s[i]);
    let spring = |x: Vec<f64>, s: Spring| follow(ts, &x, s, lag);
    let hold = PARTS.map(|part| held(ts, p, part));
    // a thread let go from above holds nothing. Her weight is on the back thread (the head's on a control without one): let
    // go, it comes onto her feet and she sinks into her knees as a puppet at rest, her chest slumped; drawn tight again, it
    // jerks her up onto her feet
    let gone = PARTS.map(|part| slack_curve(ts, p, part));
    let (hd, bk) = (&hold[Part::Head as usize], &hold[Part::Back as usize]);
    let weight = if p.parts.contains(&Part::Back) { Part::Back } else { Part::Head };
    let body = each(n, |i| hd[i].max(bk[i]));
    let off = &gone[weight as usize];
    let taut = each(n, |i| body[i] * (1.0 - off[i]));
    let snaps = slack_snaps(ts, p, weight);
    // the weight: lifted by the cross (a thread pulls, it cannot push), late, with a little bounce; the toes barely on the
    // floor while she hangs
    let z = spring(
        each(n, |i| {
            let early = (ts[i] < t0) as u8 as f64;
            let knee = |s: Part| hold[s as usize][i] + early;
            let hang = p.hang * taut[i] * knee(Part::KneeL).min(knee(Part::KneeR)).min(1.0);
            taut[i] * (hang + cross.lift[i].max(0.0)) + body[i] * p.lift * 1.2 * snaps[i]
        }),
        BODY,
    );
    let hops = landing_hops(ts, &p.landings);
    let rise = each(n, |i| z[i].max(0.0) + hops.rise[i]);
    let sag = spring(each(n, |i| body[i] * off[i]), SAG);
    let sink = each(n, |i| slack_sink(ts[i], p) * sag[i]);
    // a landing goes into the knees, and so does a slack
    let mut dip = each(n, |i| 0.8 * (-z[i]).max(0.0) + hops.dip[i] + sink[i]);
    // the shoulders under the cross, the hips under the shoulders
    let sh = spring(each(n, |i| cross.sway[i] * taut[i]), SHOULDER);
    let hp = follow(ts, &sh, HIPS, lag);
    let held_tilt = spring(each(n, |i| cross.tilt[i] * taut[i]), CHEST);
    let held_rock = spring(each(n, |i| cross.rock[i] * taut[i]), CHEST);
    let tilt = each(n, |i| 0.55 * held_tilt[i] + (sh[i] - hp[i]).atan2(TORSO) + SAG_TILT.to_radians() * sag[i]);
    let mut lean = each(n, |i| 0.6 * held_rock[i] + SAG_LEAN.to_radians() * sag[i]);
    let mut turn = spring(each(n, |i| cross.turn[i] * taut[i]), CHEST);
    turn.iter_mut().for_each(|t| *t *= 0.6);
    // the head: its world roll and pitch follow the chest's a beat late and swing past (it lolls), drooping when held; its
    // thread let go, it drops chin to chest, and drawn tight it jerks up
    let head_gone = &gone[Part::Head as usize];
    let hl = each(n, |i| hd[i] * (1.0 - head_gone[i]));
    let late = |x: &[f64]| delayed(ts, x, HEAD_DELAY * lag);
    let head_snaps = slack_snaps(ts, p, Part::Head);
    let ever = largest(hd);
    let snap = |i: usize| pulse(ts[i], t0 - SNAP[0], SNAP);
    let roll = late(&each(n, |i| tilt[i] + 0.5 * hl[i] * cross.tilt[i]));
    let roll = spring(roll, HEAD);
    let mut pitch = late(&each(n, |i| lean[i] + 0.4 * hl[i] * cross.rock[i]));
    (0..n).for_each(|i| pitch[i] += SNAP_NOD.to_radians() * (snap(i) * ever + hd[i] * head_snaps[i]));
    let pitch = spring(pitch, HEAD);
    let droop = follow(ts, &hl, BODY, lag);
    let drop = spring(each(n, |i| hd[i] * head_gone[i]), DROP);
    let mut head_tilt = each(n, |i| roll[i] - tilt[i] + 7f64.to_radians() * drop[i]);
    let mut head_nod =
        each(n, |i| pitch[i] - lean[i] + HEAD_HELD.to_radians() * droop[i] + HEAD_DROP.to_radians() * drop[i]);
    let yaw = spring(late(&turn), HEAD);
    let head_turn = each(n, |i| 0.4 * yaw[i] - 0.4 * turn[i]);
    // the knees: each under its end of the leg bar, the shin swinging under it (a control without knee threads has no leg
    // bar: nothing lifts or twitches the knees)
    let mut out = Body::default();
    for s in SIDES {
        let (part, leg) = (Part::knee(s), &legs[s as usize]);
        let has = p.parts.contains(&part) as u8 as f64;
        let k = |i: usize| hold[part as usize][i] * (1.0 - gone[part as usize][i]) * has;
        let mut h = spring(each(n, |i| k(i) * (cross.knee[s as usize][i] + SNAP_KNEE * snap(i))), KNEE);
        h.iter_mut().for_each(|h| *h = h.max(0.0));
        let th = each(n, |i| (1.0 - h[i] / leg.thigh).clamp(-1.0, 1.0).acos());
        let fwd = spring(each(n, |i| leg.thigh * th[i].sin()), SHIN);
        out.feet[s as usize] = each(n, |i| DVec3::new(0.0, -fwd[i], h[i])); // forward is -y
        out.point[s as usize] = each(n, |i| 0.55 * th[i] + (rise[i] / leg.foot.max(0.05)).clamp(0.0, 0.6).asin());
        out.report.knee_mm[s as usize] = np::py_round(largest(&h) * 1000.0, 1);
        out.knee[s as usize] = h;
    }
    // the weight over the foot that stays down
    let side = each(n, |i| hp[i] - 0.1 * (out.feet[0][i].z - out.feet[1][i].z));
    let wrist = |i: usize, s: Part| hold[s as usize][i] * (1.0 - gone[s as usize][i]);
    let leaning = spring(each(n, |i| cross.tilt[i] * wrist(i, Part::WristL).max(wrist(i, Part::WristR))), GUITAR);
    let jerked = spring(each(n, snap), GUITAR);
    let ever = largest(&hold[Part::WristL as usize]);
    let mut guitar = each(n, |i| -0.5 * leaning[i] + SNAP_NECK.to_radians() * jerked[i] * ever);
    out.report.rise_mm = np::py_round(largest(&rise) * 1000.0, 1);
    out.report.sway_mm = np::py_round(hp.iter().fold(0.0, |m: f64, x| m.max(x.abs())) * 1000.0, 1);
    out.report.sag_mm = (!p.slack.is_empty()).then(|| np::py_round(largest(&sink) * 1000.0, 1));
    out.report.cuts = p.cuts.iter().map(|c| (c.t, c.threads.clone())).collect();
    // the cuts; at her own snip she lets go of herself, nothing drops
    let mut cut_dip = vec![0.0; n];
    for c in p.cuts.iter().filter(|c| !c.snip) {
        let has = |part: Part| c.threads.contains(&part);
        let fade = |i: usize| c.own.map_or(1.0, |(a, b)| 1.0 - smoothstep((ts[i] - a) / (b - a)));
        if has(Part::Head) {
            let fall = spring(each(n, |i| step(ts[i], c.t)), DROP);
            for i in 0..n {
                let fall = fall[i] * fade(i);
                head_nod[i] += HEAD_DROP.to_radians() * fall;
                head_tilt[i] += 7f64.to_radians() * fall;
                lean[i] += 5f64.to_radians() * fall;
            }
        }
        if has(Part::KneeL) || has(Part::KneeR) {
            // standing: the knees give, she catches her weight
            let give = spring(each(n, |i| step(ts[i], c.t) - (1.0 - c.catch) * step(ts[i], c.t + 0.18)), GIVE);
            (0..n).for_each(|i| cut_dip[i] += c.give * (give[i] * fade(i)) * stands(i));
        }
        if has(Part::WristL) {
            // the neck sinks with the hand, and she lifts it
            let sunk = spring(each(n, |i| pulse(ts[i], c.t, [0.08, 0.15, 0.4])), GUITAR);
            (0..n).for_each(|i| guitar[i] -= 5f64.to_radians() * sunk[i]);
        }
        if has(Part::Back) {
            // she lands on her own feet
            let landed = spring(each(n, |i| pulse(ts[i], c.t, [0.06, 0.05, 0.3])), GIVE);
            (0..n).for_each(|i| cut_dip[i] += 0.015 * landed[i] * stands(i));
        }
    }
    dip.iter_mut().zip(&cut_dip).for_each(|(d, c)| *d += c);
    Body {
        lean,
        tilt,
        turn,
        head_tilt,
        head_nod,
        head_turn,
        rise,
        side,
        behind: vec![0.0; n],
        dip,
        cut_dip,
        guitar,
        ..out
    }
}

pub(crate) fn unit_or(v: DVec3, fallback: DVec3) -> DVec3 {
    let n = v.length();
    if n > 1e-9 { v / n } else { fallback }
}

/// The great circle from one direction to another.
struct Turning {
    a: DVec3,
    k: DVec3,
    angle: f64,
}

impl Turning {
    fn new(a: DVec3, b: DVec3) -> Self {
        let (a, b) = (unit_or(a, DVec3::Z), unit_or(b, DVec3::Z));
        let angle = a.dot(b).clamp(-1.0, 1.0).acos();
        let mut axis = a.cross(b);
        if axis.length() < 1e-6 {
            // opposite: through the horizontal
            axis = a.cross(if a.x.abs() < 0.9 { DVec3::X } else { DVec3::Y });
        }
        Turning { a, k: unit_or(axis, DVec3::Z), angle }
    }

    /// The unit vector a share `t` of the way (past 1 it goes on past the second).
    fn at(&self, t: f64) -> DVec3 {
        if self.angle < 1e-6 {
            return self.a;
        }
        let (s, c) = (self.angle * t).sin_cos();
        self.a * c + self.k.cross(self.a) * s + self.k * self.k.dot(self.a) * (1.0 - c)
    }
}

/// A hand whose thread is cut at `t_cut` falls from `start` (where it was then) and swings on its arm about `shoulder` into
/// `hang`, past it and back, settling (a pendulum's step response, in direction and reach; `start` before the cut).
pub fn hang_path(
    ts: &[f64],
    t_cut: f64,
    start: DVec3,
    shoulder: DVec3,
    hang: DVec3,
    (period, zeta): Spring,
) -> Vec<DVec3> {
    let (r0, r1) = (start - shoulder, hang - shoulder);
    let w = 2.0 * PI / period;
    let q = (1.0 - zeta * zeta).sqrt();
    let turning = Turning::new(r0, r1);
    let (l0, l1) = (r0.length(), r1.length());
    ts.iter()
        .map(|t| {
            let tau = (t - t_cut).max(0.0);
            let a = w * q * tau;
            let x = 1.0 - (-zeta * w * tau).exp() * (a.cos() + zeta / q * a.sin());
            let cl = x.clamp(0.0, 1.0);
            shoulder + ((1.0 - cl) * l0 + cl * l1) * turning.at(x)
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------------- the threads
/// The shares along a thread its `n` points lie at.
fn shares(n: usize) -> impl Iterator<Item = f64> {
    let last = (n - 1) as f64;
    let step = 1.0 / last;
    (0..n).map(move |i| if i == n - 1 { 1.0 } else { i as f64 * step })
}

/// The points of a thread from `a` to `b` whose own length is `length`: straight when it is taut (length <= |ab|), else a
/// parabola sagging under gravity, square to the chord, as deep as its length asks (L = d + 8 h^2 / 3d); a thread near the
/// vertical bows toward `side` instead (gravity has no side to pull it to).
pub fn sag(a: DVec3, b: DVec3, length: f64, side: DVec3, out: &mut [DVec3]) {
    let d = b - a;
    let dist = d.length();
    let bow = if dist < 1e-6 || length <= dist {
        DVec3::ZERO
    } else {
        let c = d / dist;
        let g = -DVec3::Z - (-c.z) * c;
        let sd = side - side.dot(c) * c;
        let q = g.length() / 0.3;
        let way = unit_or(g * q.min(1.0) + unit_or(sd, DVec3::X) * (1.0 - q).max(0.0), DVec3::X);
        (3.0 / 8.0 * dist * (length - dist)).sqrt() * way
    };
    let n = out.len();
    for (p, u) in out.iter_mut().zip(shares(n)) {
        *p = a + u * d + 4.0 * u * (1.0 - u) * bow;
    }
}

/// [`sag`] as `n` points of their own.
pub fn sag_points(a: DVec3, b: DVec3, length: f64, n: usize, side: DVec3) -> Vec<DVec3> {
    let mut out = vec![DVec3::ZERO; n];
    sag(a, b, length, side, &mut out);
    out
}

/// A thread hanging from `a`, falling with its cross: straight down `length`, fluttering sideways (`tau` s since it started
/// to fall).
pub fn dangle(a: DVec3, length: f64, tau: f64, side: DVec3, out: &mut [DVec3]) {
    let (w0, w1) = (0.06 * length * (9.0 * tau + 0.7).sin(), 0.03 * length * (14.0 * tau).sin());
    let side = unit_or(side, DVec3::Z);
    let n = out.len();
    for (p, s) in out.iter_mut().zip(shares(n)) {
        *p = a - DVec3::Z * (s * length) + ((PI * s).sin() * w0 + w1 * s * s) * side;
    }
}

/// The piece left on the cross `tau` s after its thread was cut at `c`: yanked up through its anchor `a` and out above it
/// in [`YANK`] s (the material a distance s from `a` sits s - D(tau) down the old line, or above `a` once that is
/// negative), its free end whipping sideways.
pub fn cut_upper(a: DVec3, c: DVec3, tau: f64, side: DVec3, out: &mut [DVec3]) {
    let length = (c - a).length();
    let down = unit_or(c - a, -DVec3::Z);
    let gone = (length + 0.6) * (tau.max(0.0) / YANK).powf(1.6);
    let whip = 0.12 * (20.0 * tau).sin() * (-5.0 * tau).exp();
    let side = unit_or(side, DVec3::Z);
    let n = out.len();
    for (p, u) in out.iter_mut().zip(shares(n)) {
        let q = u * length - gone;
        let share = u * length / length.max(1e-6);
        *p = if q >= 0.0 { a + q * down } else { a - DVec3::Z * q } + whip * share * share * side;
    }
}

/// The piece left on her `tau` s after its thread was cut at `c` (its other end `b` on her): it swings down over her from
/// the line it held toward `drape` (its far end first) over [`FALL`] s, and [`SLIDE`] s after the cut slides off (from
/// where `b` was then, `b_slide`) and drops onto the floor at `floor_z`, lying there in loose curls.
#[allow(clippy::too_many_arguments)]
pub fn cut_lower(
    b: DVec3,
    c: DVec3,
    tau: f64,
    drape: DVec3,
    floor_z: f64,
    b_slide: Option<DVec3>,
    radius: f64,
    out: &mut [DVec3],
) {
    let n = out.len();
    let length = (c - b).length();
    let way = unit_or(drape, -DVec3::Z);
    let turning = Turning::new(c - b, way);
    let ds = length / (n - 1) as f64;
    let swung = tau.max(0.0) / FALL;
    let mut p = b_slide.filter(|_| tau >= SLIDE).unwrap_or(b);
    for (i, (o, s)) in out.iter_mut().zip(shares(n)).enumerate() {
        if i > 0 {
            p += ds * turning.at((swung * swung * (0.55 + 0.45 * s)).clamp(0.0, 1.0));
        }
        *o = p;
    }
    if tau >= SLIDE {
        let drop = 0.5 * GRAVITY * (tau - SLIDE) * (tau - SLIDE);
        // a thread on the floor lies in curls
        let across = unit_or(way.cross(DVec3::Z), DVec3::X);
        let coil = ((tau - SLIDE) / 0.6).min(1.0) * 0.18 * length;
        for (o, s) in out.iter_mut().zip(shares(n)) {
            o.z -= drop;
            if o.z <= floor_z + radius {
                o.z = floor_z + radius;
                *o += coil * (2.0 * PI * 1.5 * s).sin() * s * across;
            }
        }
    }
}

/// The point a share `u` along a polyline by its length.
pub fn point_at(p: &[DVec3], u: f64) -> DVec3 {
    let whole: f64 = p.windows(2).fold(0.0, |s, w| s + (w[1] - w[0]).length());
    let x = u * whole;
    if x >= whole {
        return p[p.len() - 1];
    }
    let mut s = 0.0;
    for w in p.windows(2) {
        let d = (w[1] - w[0]).length();
        if x < s + d {
            return if x <= s { w[0] } else { (w[1] - w[0]) / d * (x - s) + w[0] };
        }
        s += d;
    }
    p[p.len() - 1]
}

/// How hard a thread shakes when it snaps taut: its size (m), how fast (1/s), how long (s).
pub const TWANG: [f64; 3] = [0.012, 11.0, 0.12];

/// The sideways shake at its middle of a thread that snapped taut `tau` s ago, dying out; a share `u` along it takes
/// `sin(pi u)` of it (its first mode).
pub fn twang(tau: f64, [amp, freq, decay]: [f64; 3]) -> f64 {
    if tau < 0.0 { 0.0 } else { amp * (-tau / decay).exp() * (2.0 * PI * freq * tau).sin() }
}

/// A thread let go by a `slack` with `curl` does not hang in one plane (one hanging toward the camera reads taut): its
/// sideways offset a share `u` along it, of 1 m of it: a wave and a half, nothing at its ends.
pub fn curl(u: f64) -> f64 {
    (3.0 * PI * u).sin() * (PI * u).sin()
}

/// A thread from the control's eye `a` to its end on her `b`, its own length `length`: straight while it pulls; let go by a
/// slack (`gone`, [`slack_curve`]) it is paid out `give` m past her (and past what the control moved away) and sags, and
/// with `curls` > 0 curls sideways that share of what it is paid out.
#[allow(clippy::too_many_arguments)]
pub fn held_thread(a: DVec3, b: DVec3, length: f64, gone: f64, give: f64, curls: f64, side: DVec3, out: &mut [DVec3]) {
    let paid = if gone > 0.0 { gone * (give + ((a - b).length() - length).max(0.0)) } else { 0.0 };
    sag(a, b, length + paid, side, out);
    if curls > 0.0 && paid > 0.0 {
        let n = out.len();
        out.iter_mut().zip(shares(n)).for_each(|(p, u)| *p += curls * paid * curl(u) * side);
    }
}
