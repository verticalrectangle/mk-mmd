//! The property store: every animated or driven scalar property of a scene (a *slot*) on a frame, as Blender 4.2's
//! animation system writes it before the dependency graph evaluates transforms.
//!
//! What Blender does, as its numbers show it (`tests/blender/anim_cases.py`, `tests/anim.rs`):
//! - Every F-curve of a datablock's action is evaluated at the frame (the `fcurve` module's rules) and written to its
//!   property, in the action's order: of two curves on one property the later wins. Without NLA tracks the action's
//!   `action_influence` and `action_blend_type` are ignored (an action at 0.5 blending by addition writes whole).
//! - An animation data whose NLA runs (the `nla` module's rules) has every channel its action or a strip of an
//!   evaluated track keys written, each frame: `Stack::plan` once (a strip's `strip_time` and `influence` curves at
//!   the control frame it gives), then each channel blended through the layers that play (a quaternion's four slots
//!   one channel); a written channel nothing plays takes its property's default (`nla::default_of`; a property it
//!   does not know, a custom one, is an [`Unsupported`] and takes its stored value). A stack `nla` refuses
//!   (transition, meta and sound strips, strip modifiers, tweak mode) is an [`Unsupported`] naming the strip, and its
//!   action alone is evaluated. Integer and boolean properties through the NLA are blended, then truncated (not
//!   measured).
//! - Baked samples (`sampled`) interpolate linearly and hold beyond their ends whatever the curve's extrapolation.
//! - A muted curve, a curve without keys or modifiers, and a curve whose path names nothing (a deleted bone, a
//!   missing constraint) write nothing: the property holds its stored value ([`Animation::ignored`] lists them).
//! - The write is the property's setter's: a float is clamped to its hard range and stored in 32 bits (a shape key's
//!   `value` to `[slider_min, slider_max]`, a constraint's `influence` to [0, 1], a camera's `lens` and
//!   `sensor_width` to at least 1, `clip_start` to at least 1e-6, an empty's `empty_display_size` to
//!   [0.0001, 1000], a custom property to its UI range); an integer, boolean or enum property takes the value
//!   truncated toward zero (`2.6` is 2, `-1.5` is -1, a boolean `0.84` is false). A curve made by keying the property
//!   carries Blender's flags (integer: rounded half up first; boolean and enum: every segment and both ends hold),
//!   which the scene file gives per curve; a curve made by `fcurves.new` has none and is truncated only.
//! - Drivers run after the action, in dependency order (a driver reading a driven property reads its driven value),
//!   and win over a curve on the same property. A driver's value: its variables (each stored in 32 bits), combined
//!   (average and sum in 32 bits), mapped through its curve (its keys at the driver's value, or its Generator, or
//!   passed on), written by the setter as above. A scripted expression that fails (division by zero, a domain error)
//!   makes the driver's value 0 (then mapped and written as any). A node socket's `default_value` is written
//!   unclamped (a factor socket driven to 2 holds 2).
//! - Scripted expressions (Blender's simple expression evaluator): numbers, the variables, `pi`, `True`, `False`,
//!   `frame` (the frame, fractional), `+ - * /`, unary signs, comparisons (`== != < <= > >=`, 1 or 0), `and`, `or`,
//!   `not`, `a if c else b`, and the functions `abs min max clamp lerp smoothstep pow exp log sqrt sin cos tan asin
//!   acos atan atan2 fmod radians degrees floor ceil trunc round int`; `round` is half away from zero, `int` and
//!   `trunc` toward zero, `fmod` takes the dividend's sign, `log(x, b)` is `ln x / ln b`, `smoothstep(a, b, x)` is
//!   `t² (3 - 2t)` of `t = clamp((x - a) / (b - a))` (also when `a > b`), `lerp(a, b, t)` is `a + (b - a) t`.
//!   An expression Blender hands to Python (`is_simple_expression` false: `**` is one) is an [`Unsupported`]; we
//!   evaluate it with the same parser when it parses.
//!
//! Constant and linear segments and linear extrapolation are computed in 32-bit floats with Blender's operations
//! (`fcurve::linear_value`: `v0 + ((frame - f0) (v1 - v0)) / (f1 - f0)`, multiplying first;
//! `fcurve::extrapolated_value`), which give its very floats (`1 + 0.2 * -3` is 0.39999998 there, not the 0.4
//! nearest the exact value: `trunc(2.5 * v)` is 0, not 1); Bezier segments in 64 bits as the `fcurve` module does
//! them, here by Newton's method where the segment's time is monotone (the module's bisection where it is not): the
//! two agree within 1e-9 but where the time stands still (handles fitted to the span both ways: there `t` is known to
//! the cube root of the precision in both, 1e-5 of the value).
//!
//! Speed: the keys are read where the scene holds them (no copy), but for curves with Bezier keys, which are built
//! as `fcurve::Curve`s too (their keys copied, 56 bytes a key: 16 MB on the bench) for the non-monotone Bezier
//! segments and the ends along a handle. A caller-held [`State`] keeps each curve's last segment,
//! so frames in order cost one comparison a curve; a frame far from the last is found by guessing its key from the
//! curve's spacing and galloping from there. Nothing allocates per frame.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{anyhow, bail, ensure, Result};
use crate::scene::Val;

use crate::fcurve::{self, Extrapolation, Interpolation, ValueKind};
use crate::frame::Unsupported;
use crate::scene::{self, Generic, Owner, Scene};
use crate::nla;
use crate::shapes;

/// The store: one slot per animated or driven scalar property. Borrows the scene's key arrays.
#[derive(Debug, Clone)]
pub struct Animation<'a> {
    scene: &'a Scene,
    /// Tells a thread's values computed ahead ([`State`]) of this store from another's.
    id: u64,
    slots: Arc<Vec<Slot>>,
    writes: Arc<Vec<Write>>,
    /// Per slot: its value as saved (what holds when nothing writes it).
    stored: Arc<Vec<f64>>,
    /// Action curves (`..n_action`, in write order), then driver curves with keys.
    curves: Arc<Vec<CurveRef>>,
    n_action: usize,
    /// Action curves appended after the others by [`Animation::append`] (indices into `curves`), evaluated right
    /// after `..n_action`.
    appended: Arc<Vec<u32>>,
    beziers: Arc<Vec<std::sync::Arc<fcurve::Curve>>>,
    /// Slots set to their stored value before the curves (those no curve writes).
    reset: Arc<Vec<u32>>,
    /// Drivers whose variables are properties, in dependency order.
    drivers: Arc<Vec<CDriver>>,
    /// Drivers that read a transform (or a property such a driver drives), in dependency order.
    deferred: Arc<Vec<CDriver>>,
    transform: Arc<Vec<TransformDriver>>,
    /// Every driver variable and where its value comes from ([`Animation::driver_variables`]).
    variables: Arc<Vec<DriverVariable>>,
    max_vars: usize,
    by_owner: Arc<HashMap<Owner, usize>>,
    by_slot: Arc<HashMap<(usize, String, usize), usize>>,
    unsupported: Arc<Vec<Unsupported>>,
    ignored: Arc<Vec<String>>,
    /// The animation data whose NLA runs.
    groups: Arc<Vec<NlaGroup>>,
}

/// An animation data whose NLA runs: its stack, its channels, which curve each layer plays for each channel.
#[derive(Debug, Clone)]
struct NlaGroup {
    stack: nla::Stack,
    /// Per track, its first strip's layer number.
    track_base: Vec<u32>,
    /// The animation data's action's layer number (the last).
    action_layer: usize,
    channels: Vec<NChannel>,
    /// Columns: a scalar channel one, a quaternion four.
    width: usize,
    /// `[layer * width + column]`: index into `curves`, or `NONE`.
    table: Vec<u32>,
    /// Per strip layer: its `strip_time` and `influence` curves (indices into `curves`, or `NONE`).
    controls: Vec<[u32; 2]>,
}

#[derive(Debug, Clone)]
struct NChannel {
    /// A scalar's one slot, or a quaternion's four (`n`).
    slots: [u32; 4],
    n: u8,
    column: u32,
    default: f64,
    mix: nla::Mix,
}

const NONE: u32 = u32::MAX;

/// [`Animation::changes`]: the slots whose values may differ.
#[derive(Default)]
pub(crate) struct StoreChanges {
    /// On any frame.
    pub everywhere: Vec<usize>,
    /// Those of action curves whose keys changed (the curve, its slot).
    pub curves: Vec<(usize, usize)>,
    /// Driven by one of these.
    pub driven: Vec<usize>,
}

/// A new identity for a store or a part (what a thread's values computed ahead were made for).
fn next_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The [`Unsupported`] reason the store gives each [`TransformDriver`] (the evaluator, which runs them, drops it).
pub const DEFERRED: &str = "reads a transform: the evaluator runs it (`transform_drivers`)";

/// A part of the store: the curves, NLA stacks and drivers that write some slots ([`Animation::part`]).
#[derive(Debug, Clone, Default)]
pub struct Part {
    reset: Vec<u32>,
    action: Vec<u32>,
    groups: Vec<u32>,
    drivers: Vec<u32>,
    /// Its identity (0: the empty part); a clone keeps it.
    id: u64,
}

impl Part {
    /// How many curves, stacks and drivers it runs.
    pub fn size(&self) -> (usize, usize, usize) {
        (self.action.len(), self.groups.len(), self.drivers.len())
    }
}

/// The places in a list by the slot each names.
struct By {
    start: Vec<u32>,
    at: Vec<u32>,
}

impl By {
    /// `slots`: each place's slot, in order.
    fn new(n: usize, pairs: &[(u32, u32)]) -> By {
        let mut start = vec![0; n + 1];
        pairs.iter().for_each(|p| start[p.0 as usize + 1] += 1);
        (0..n).for_each(|i| start[i + 1] += start[i]);
        let mut next = start.clone();
        let mut at = vec![0; pairs.len()];
        for &(slot, place) in pairs {
            at[next[slot as usize] as usize] = place;
            next[slot as usize] += 1;
        }
        By { start, at }
    }

    fn of(&self, slot: u32) -> &[u32] {
        &self.at[self.start[slot as usize] as usize..self.start[slot as usize + 1] as usize]
    }
}

/// [`Animation::parts`].
pub struct Parts<'s, 'a> {
    of: &'s Animation<'a>,
    /// Slot -> its driver.
    driver_of: Vec<u32>,
    /// Places in the store's resets, its action's curves and its stacks.
    reset: By,
    action: By,
    groups: By,
    /// The action's curves in the order they run.
    curves: Vec<u32>,
}

/// Scratch of [`Parts::part`]: the slots found so far.
#[derive(Default)]
pub struct Need {
    seen: Vec<bool>,
    slots: Vec<u32>,
}

impl Parts<'_, '_> {
    /// [`Animation::part`], its cost that of the part and not of the store.
    pub fn part(&self, slots: impl IntoIterator<Item = usize>, need: &mut Need) -> Part {
        need.seen.resize(self.driver_of.len(), false);
        let mut stack: Vec<usize> = slots.into_iter().collect();
        let mut drivers = Vec::new();
        while let Some(s) = stack.pop() {
            if std::mem::replace(&mut need.seen[s], true) {
                continue;
            }
            need.slots.push(s as u32);
            let i = self.driver_of[s];
            if i != u32::MAX {
                drivers.push(i);
                stack.extend(self.of.drivers[i as usize].vars.iter().filter_map(|v| match v {
                    Var::Slot(x) => Some(*x as usize),
                    _ => None,
                }));
            }
        }
        let places = |by: &By| {
            let mut out: Vec<u32> = need.slots.iter().flat_map(|&s| by.of(s)).copied().collect();
            out.sort_unstable();
            out.dedup();
            out
        };
        drivers.sort_unstable();
        let part = Part {
            id: next_id(),
            reset: places(&self.reset).into_iter().map(|i| self.of.reset[i as usize]).collect(),
            action: places(&self.action).into_iter().map(|i| self.curves[i as usize]).collect(),
            groups: places(&self.groups),
            drivers,
        };
        need.slots.drain(..).for_each(|s| need.seen[s as usize] = false);
        part
    }
}

/// One animated or driven scalar property.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Slot {
    /// Index into `Scene::anim`.
    pub owner: usize,
    /// The RNA path as the F-curve has it.
    pub path: String,
    pub index: usize,
}

/// A caller-held evaluation state, one per thread: each curve's last segment, scratch for drivers.
#[derive(Debug, Clone, Default)]
pub struct State {
    cursor: Vec<u32>,
    plans: Vec<nla::Plan>,
    scratch: Vec<f64>,
    ahead: Ahead,
}

/// How many frames a thread walking frames in order evaluates the action curves for at once: each curve's keys are
/// read once for all of them, from the cache, instead of once a frame.
const AHEAD: usize = 8;

/// The action curves' values (as stored in their slots) computed ahead, for a thread walking frames in order: the
/// same function of the frame as a frame evaluated alone (a curve's value does not depend on its cursor).
#[derive(Debug, Clone, Default)]
struct Ahead {
    /// What they are of: the store's identity and the part's (`u64::MAX`: the whole store's action curves); `(0, 0)`
    /// none.
    of: (u64, u64),
    /// The frame asked last (of `of`), and how far it was from the one before.
    last: Option<f64>,
    step: Option<f64>,
    /// The list's slots.
    slots: Vec<u32>,
    /// The frames computed, and per frame `j` the list's values in its order (`values[j * n + k]`).
    frames: Vec<f64>,
    values: Vec<f64>,
}

/// A driver the evaluator finishes: it reads a transform (`TRANSFORMS`, `ROTATION_DIFF`, `LOC_DIFF`), or a property
/// such a driver drives. [`Animation::eval`] leaves its slot at the stored value; the evaluator calls
/// [`Animation::eval_transform_driver`] for each, in this list's order, once the transforms it reads are known.
#[derive(Debug, Clone)]
pub struct TransformDriver {
    /// The slot it drives.
    pub slot: usize,
    /// `driver of objects 'x' on 'path[0]'`.
    pub what: String,
    /// The targets it reads, in the order `eval_transform_driver` takes them (empty when it only reads properties).
    pub targets: Vec<TargetRef>,
    /// The slots its variables read (properties: another driver's slot, a keyed one, a stored one).
    pub reads: Vec<usize>,
}

/// A driver variable: its driver (`Scene::anim[anim].drivers[driver]`), its index there, and where its value on a
/// frame comes from (what Blender writes into `variables[var].targets[0].value` when it runs the driver).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriverVariable {
    pub anim: usize,
    pub driver: usize,
    pub var: usize,
    pub source: VarSource,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VarSource {
    /// The slot's value on the frame (stored as a 32-bit float).
    Slot(usize),
    /// The value the scene file resolved (a property nothing animates, or a driver the store does not run).
    Const(f64),
    /// Read from transforms: [`Animation::transform_variable_value`] of transform driver `driver`'s variable `var`
    /// (the evaluator's `transform_variable`).
    Transform { driver: usize, var: usize },
}

/// A transform a driver reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TargetRef {
    /// Index into `Scene::objects`.
    pub object: usize,
    /// The pose bone's index in the armature (`Pose::bones` order), for a bone target.
    pub bone: Option<usize>,
    /// Read in its local space (`LOCAL_SPACE` of a `TRANSFORMS` or `LOC_DIFF` variable).
    pub local: bool,
}

/// How a slot's property stores a written value.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Write {
    Float(f64, f64),
    Int(f64, f64),
    Bool,
    Enum,
}

impl Write {
    #[inline]
    fn apply(self, v: f64) -> f64 {
        match self {
            Write::Float(lo, hi) => v.max(lo).min(hi) as f32 as f64,
            Write::Int(lo, hi) => v.trunc().max(lo).min(hi),
            Write::Bool => (v.trunc() != 0.0) as u8 as f64,
            Write::Enum => v.trunc(),
        }
    }
}

const DISCRETE: u8 = 1;
const INTEGER: u8 = 2;
const LINEAR_EXTRAPOLATION: u8 = 4;
/// Every key linear (the interpolation codes are not read).
const ALL_LINEAR: u8 = 8;
/// Every key constant.
const ALL_CONSTANT: u8 = 16;
/// The curve has keys of its own (`scene::FCurve::own`), not the scene's arrays'.
const OWN: u8 = 32;
const NO_BEZIER: u32 = u32::MAX;
const KEY_SNAP: f32 = 1e-4;
const INTERP_CONSTANT: u8 = scene::Interp::Constant as u8;
const INTERP_LINEAR: u8 = scene::Interp::Linear as u8;
const INTERP_BEZIER: u8 = scene::Interp::Bezier as u8;
const FLT_MAX: f64 = f32::MAX as f64;

/// A curve: its keys in the scene's arrays; a curve with Bezier keys also built as an `fcurve::Curve`, which
/// evaluates its Bezier segments (and its ends along a Bezier key's handle).
#[derive(Debug, Clone, Copy)]
struct CurveRef {
    /// The first and last keys' frames (kept here: reading them from the arrays costs two cache lines a curve).
    first: f32,
    last: f32,
    start: u32,
    len: u32,
    slot: u32,
    bezier: u32,
    /// The curve's first row in the handle arrays (for a curve with Bezier keys).
    ext: u32,
    flags: u8,
    /// Its F-curve (`Scene::fcurves`): what a derived store ([`Animation::derive`]) recompiles.
    fcurve: u32,
}

/// What a curve's record and keys give the store, whatever slot it writes: made once per record
/// (`scene::FCurve`'s memo), so a new version of the scene reads the keys of the curves it changes only.
struct CompiledCurve {
    first: f32,
    last: f32,
    flags: u8,
    bezier: Option<std::sync::Arc<fcurve::Curve>>,
}

impl CompiledCurve {
    fn new(scene: &Scene, fc: &scene::FCurve, kind: ValueKind) -> Result<CompiledCurve> {
        let k = scene.curve_keys(fc);
        let extrapolation = Extrapolation::from_blender(&fc.extrapolation)?;
        let mut flags = if fc.own.is_some() { OWN } else { 0 };
        if kind.discrete {
            flags |= DISCRETE;
        }
        if kind.integer {
            flags |= INTEGER;
        }
        // Baked samples hold beyond their ends whatever the curve's extrapolation.
        if extrapolation == Extrapolation::Linear && !fc.sampled {
            flags |= LINEAR_EXTRAPOLATION;
        }
        let fast = k.interp.iter().all(|&c| c == INTERP_CONSTANT || c == INTERP_LINEAR);
        if k.interp.iter().all(|&c| c == INTERP_LINEAR) {
            flags |= ALL_LINEAR;
        } else if k.interp.iter().all(|&c| c == INTERP_CONSTANT) {
            flags |= ALL_CONSTANT;
        }
        if let Some(i) = k.frame.windows(2).position(|w| !(w[0] <= w[1])) {
            bail!("keys not sorted by frame (key {i})");
        }
        let mut bezier = None;
        if !fast {
            let ext = k.ext.ok_or_else(|| anyhow!("a Bezier key without handles in the scene file"))?;
            let keys = (0..k.len())
                .map(|i| {
                    let interpolation = match scene::Interp::from_code(k.interp[i])? {
                        scene::Interp::Constant => Interpolation::Constant,
                        scene::Interp::Linear => Interpolation::Linear,
                        scene::Interp::Bezier => Interpolation::Bezier,
                        other => bail!("key interpolation {other:?} (an easing) is not implemented"),
                    };
                    let (l, r) = (ext.handle_left(i), ext.handle_right(i));
                    Ok(fcurve::Key {
                        frame: k.frame[i] as f64,
                        value: k.value[i] as f64,
                        left: [l[0] as f64, l[1] as f64],
                        right: [r[0] as f64, r[1] as f64],
                        interpolation,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            bezier = Some(std::sync::Arc::new(fcurve::Curve::new(keys, extrapolation, kind, &[])?));
        }
        let (first, last) = (k.frame.first().copied().unwrap_or(0.0), k.frame.last().copied().unwrap_or(0.0));
        Ok(CompiledCurve { first, last, flags, bezier })
    }
}

#[derive(Debug, Clone)]
struct CDriver {
    /// `Scene::anim[.0].drivers[.1]`.
    origin: (u32, u32),
    slot: u32,
    what: String,
    kind: DKind,
    vars: Vec<Var>,
    map: DMap,
}

#[derive(Debug, Clone)]
enum DKind {
    Average,
    Sum,
    Min,
    Max,
    Expr(Expr),
}

#[derive(Debug, Clone)]
enum Var {
    Slot(u32),
    Const(f64),
    /// A variable read from transforms: its first target's index in the driver's `targets`.
    Transform { first: usize, kind: TKind },
}

#[derive(Debug, Clone, Copy)]
enum TKind {
    Channel(shapes::Channel, shapes::ChannelRotation, shapes::Space),
    RotationDiff,
    LocDiff(shapes::Space, shapes::Space),
}

/// What a driver's curve does to the driver's value.
#[derive(Debug, Clone)]
enum DMap {
    Pass,
    Generator(Vec<f64>, bool),
    /// Index into `curves`.
    Keys(usize),
}

impl<'a> Animation<'a> {
    pub fn new(scene: &'a Scene) -> Result<Animation<'a>> {
        let mut a = Animation {
            scene,
            id: next_id(),
            slots: Arc::default(),
            writes: Arc::default(),
            stored: Arc::default(),
            curves: Arc::default(),
            n_action: 0,
            appended: Arc::default(),
            beziers: Arc::default(),
            reset: Arc::default(),
            drivers: Arc::default(),
            deferred: Arc::default(),
            transform: Arc::default(),
            variables: Arc::default(),
            max_vars: 0,
            by_owner: Arc::new(scene.anim.iter().enumerate().map(|(i, ad)| (ad.owner.clone(), i)).collect()),
            by_slot: Arc::default(),
            unsupported: Arc::default(),
            ignored: Arc::default(),
            groups: Arc::default(),
        };
        // The actions' curves: those played as they are first, the NLA stacks after.
        let mut stacks = Vec::new();
        for (oi, ad) in scene.anim.iter().enumerate() {
            let who = owner_label(&ad.owner);
            if !ad.nla_tracks.is_empty() || ad.use_tweak_mode {
                match stack_of(scene, ad) {
                    Ok(stack) if stack.nla() => {
                        stacks.push((oi, stack));
                        continue;
                    }
                    Ok(_) => {}
                    Err(e) => a.note(&who, &format!("{e:#}: its action alone is evaluated")),
                }
            }
            let Some(name) = &ad.action else { continue };
            let action = scene.action(name)?;
            if action.use_cyclic && action.use_frame_range {
                a.note(&format!("action '{name}'"), "a cyclic manual frame range: evaluated as not cyclic");
            }
            for &ci in &action.fcurves {
                let fc = &scene.fcurves[ci];
                let Some(slot) = a.action_curve(scene, oi, fc) else { continue };
                match a.curve_ref(scene, ci, slot, curve_kind(fc)) {
                    Ok(c) => Arc::make_mut(&mut a.curves).push(c),
                    Err(e) => {
                        let at = format!("curve on {who} '{}[{}]'", fc.data_path, fc.array_index);
                        a.note(&at, &format!("{e:#}: holds its stored value"));
                    }
                }
            }
        }
        a.n_action = a.curves.len();
        for (oi, stack) in stacks {
            let group = a.nla_group(scene, oi, stack)?;
            Arc::make_mut(&mut a.groups).push(group);
        }
        let mut written = vec![false; a.slots.len()];
        for c in &a.curves[..a.n_action] {
            written[c.slot as usize] = true;
        }
        for g in a.groups.iter() {
            for ch in &g.channels {
                for &sl in &ch.slots[..ch.n as usize] {
                    written[sl as usize] = true;
                }
            }
        }
        // The drivers' slots first (a variable may read a property a later datablock's driver drives).
        let mut pending = Vec::new();
        for (oi, ad) in scene.anim.iter().enumerate() {
            let who = owner_label(&ad.owner);
            for (di, d) in ad.drivers.iter().enumerate() {
                let fc = &scene.fcurves[d.fcurve];
                let at = format!("driver of {who} on '{}[{}]'", fc.data_path, fc.array_index);
                if fc.mute {
                    Arc::make_mut(&mut a.ignored).push(format!("{at}: muted"));
                    continue;
                }
                let prop = property(scene, &ad.owner, &fc.data_path, fc.array_index.max(0) as usize);
                let Some((write, stored)) = a.resolve(&at, prop) else { continue };
                let slot = a.slot_for(oi, &fc.data_path, fc.array_index.max(0) as usize, write, stored);
                pending.push((oi, di, d, slot, at));
            }
        }
        written.resize(a.slots.len(), false);
        a.reset = Arc::new((0..a.slots.len() as u32).filter(|&s| !written[s as usize]).collect());
        // Compile them.
        let mut compiled: Vec<(CDriver, Vec<TargetRef>)> = Vec::new();
        let mut refused = Vec::new();
        for (oi, di, d, slot, at) in pending {
            match a.compile_driver(scene, oi, di, d, slot, &at) {
                Ok(Some(c)) => compiled.push(c),
                Ok(None) => {}
                Err(e) => {
                    a.note(&at, &format!("{e:#}: holds its stored value"));
                    refused.push((oi, di, d));
                }
            }
        }
        a.order_drivers(compiled)?;
        a.list_variables(&refused);
        a.max_vars = a.drivers.iter().chain(a.deferred.iter()).map(|d| d.vars.len()).max().unwrap_or(0);
        Ok(a)
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn slots(&self) -> &[Slot] {
        &self.slots
    }
    /// The list itself, shared by the stores derived from one another while no slot is added.
    pub fn slot_list(&self) -> &Arc<Vec<Slot>> {
        &self.slots
    }

    /// The slot of a property, `None` when nothing animates or drives it (the scene's stored value holds).
    pub fn slot(&self, owner: &scene::Owner, path: &str, index: usize) -> Option<usize> {
        let &o = self.by_owner.get(owner)?;
        self.by_slot.get(&(o, path.to_string(), index)).copied()
    }

    /// A slot's value as saved in the scene (what [`Animation::eval`] gives a slot nothing writes on the frame).
    pub fn stored(&self, slot: usize) -> f64 {
        self.stored[slot]
    }

    /// A fresh per-thread state for [`Animation::eval_with`].
    pub fn state(&self) -> State {
        State {
            cursor: vec![0; self.curves.len()],
            plans: vec![nla::Plan::default(); self.groups.len()],
            scratch: vec![0.0; self.max_vars],
            ahead: Ahead::default(),
        }
    }

    /// Every slot's value on `frame` (`values.len() == self.len()`): F-curves, then the drivers whose variables are
    /// properties, in dependency order. Needs nothing in `values` on entry. Allocates its state: frames in a loop
    /// want [`Animation::eval_with`].
    pub fn eval(&self, frame: f64, values: &mut [f64]) -> Result<()> {
        self.eval_with(&mut self.state(), frame, values)
    }

    /// [`Animation::eval`] with a caller-held state (one per thread; frames in any order).
    pub fn eval_with(&self, state: &mut State, frame: f64, values: &mut [f64]) -> Result<()> {
        ensure!(values.len() == self.slots.len(), "anim: {} values for {} slots", values.len(), self.slots.len());
        ensure!(state.cursor.len() == self.curves.len(), "anim: a state of another store");
        for &s in self.reset.iter() {
            values[s as usize] = self.stored[s as usize];
        }
        let list = (0..self.n_action).chain(self.appended.iter().map(|&c| c as usize));
        self.action(u64::MAX, list, self.n_action + self.appended.len(), state, frame, values);
        for (g, plan) in self.groups.iter().zip(state.plans.iter_mut()) {
            self.eval_group(g, plan, &mut state.cursor, frame, values);
        }
        for d in self.drivers.iter() {
            self.run_driver(d, state, frame, values, &[])?;
        }
        Ok(())
    }

    /// What writes `slots` (and what the drivers among those writers read, recursively; a slot a
    /// [`TransformDriver`] writes is the caller's to run, with its `reads`): the part [`Animation::eval_part`]
    /// evaluates.
    pub fn part(&self, slots: impl IntoIterator<Item = usize>) -> Part {
        self.parts().part(slots, &mut Need::default())
    }

    /// What finds many parts of the store: what writes each slot, looked up once.
    pub fn parts(&self) -> Parts<'_, 'a> {
        let n = self.slots.len();
        let mut driver_of = vec![u32::MAX; n];
        for (i, d) in self.drivers.iter().enumerate() {
            driver_of[d.slot as usize] = i as u32;
        }
        let curves: Vec<u32> = (0..self.n_action as u32).chain(self.appended.iter().copied()).collect();
        let by = |slots: &mut dyn Iterator<Item = u32>| By::new(n, &slots.enumerate().map(|(i, s)| (s, i as u32)).collect::<Vec<_>>());
        let channels = self.groups.iter().enumerate().flat_map(|(g, of)| of.channels.iter().flat_map(move |ch| ch.slots[..ch.n as usize].iter().map(move |&s| (s, g as u32))));
        Parts {
            of: self,
            driver_of,
            reset: by(&mut self.reset.iter().copied()),
            action: by(&mut curves.iter().map(|&c| self.curves[c as usize].slot)),
            groups: By::new(n, &channels.collect::<Vec<_>>()),
            curves,
        }
    }

    /// [`Animation::eval_with`] of a [`Part`] only: the other slots of `values` are left as they are.
    pub fn eval_part(&self, part: &Part, state: &mut State, frame: f64, values: &mut [f64]) -> Result<()> {
        ensure!(values.len() == self.slots.len(), "anim: {} values for {} slots", values.len(), self.slots.len());
        ensure!(state.cursor.len() == self.curves.len(), "anim: a state of another store");
        for &s in &part.reset {
            values[s as usize] = self.stored[s as usize];
        }
        self.action(part.id, part.action.iter().map(|&c| c as usize), part.action.len(), state, frame, values);
        for &g in &part.groups {
            let g = g as usize;
            self.eval_group(&self.groups[g], &mut state.plans[g], &mut state.cursor, frame, values);
        }
        for &d in &part.drivers {
            self.run_driver(&self.drivers[d as usize], state, frame, values, &[])?;
        }
        Ok(())
    }

    /// The action curves `list` (`len` of them, indices into `curves`) on `frame` into their slots. A thread asking
    /// frames that go up in equal steps gets them computed [`AHEAD`] frames at a time ([`Ahead`]): each value is the
    /// one this frame alone gives, in the same arithmetic.
    fn action(&self, part: u64, list: impl Iterator<Item = usize> + Clone, len: usize, state: &mut State, frame: f64, values: &mut [f64]) {
        let State { cursor, ahead: a, .. } = state;
        let of = (self.id, part);
        if a.of != of {
            (a.of, a.last, a.step) = (of, None, None);
            a.frames.clear();
            a.slots.clear();
            a.slots.extend(list.clone().map(|c| self.curves[c].slot));
        }
        if let Some(j) = a.frames.iter().position(|f| f.to_bits() == frame.to_bits()) {
            a.last = Some(frame);
            for (&s, &v) in a.slots.iter().zip(&a.values[j * len..(j + 1) * len]) {
                values[s as usize] = v;
            }
            return;
        }
        let step = a.last.map(|l| frame - l);
        // Steady steps only: a thread that goes from one run of frames to another jumps once.
        let steady = step.filter(|&s| s > 0.0 && s.is_finite() && (a.step.is_none() || a.step == Some(s)));
        (a.last, a.step) = (Some(frame), step);
        a.frames.clear();
        let Some(step) = steady.filter(|_| len > 0) else {
            for c in list {
                let cr = &self.curves[c];
                let v = self.curve_value(cr, &mut cursor[c], frame);
                values[cr.slot as usize] = self.writes[cr.slot as usize].apply(v);
            }
            return;
        };
        let frames: [f64; AHEAD] = std::array::from_fn(|j| frame + step * j as f64);
        let single = frames.map(|f| f as f32);
        a.frames.extend_from_slice(&frames);
        a.values.resize(AHEAD * len, 0.0);
        for (k, c) in list.enumerate() {
            let cr = &self.curves[c];
            let mut v = [0.0; AHEAD];
            self.curve_values(cr, &mut cursor[c], &frames, &single, &mut v);
            let w = self.writes[cr.slot as usize];
            for (j, v) in v.into_iter().enumerate() {
                a.values[j * len + k] = w.apply(v);
            }
        }
        for (&s, &v) in a.slots.iter().zip(&a.values[..len]) {
            values[s as usize] = v;
        }
    }

    /// [`Animation::curve_value`] on frames that go up (`single`: them in 32 bits), the keys around them read once.
    fn curve_values(&self, c: &CurveRef, cursor: &mut u32, frames: &[f64; AHEAD], single: &[f32; AHEAD], out: &mut [f64; AHEAD]) {
        let n = c.len as usize;
        let (fr, va, interp, _) = self.keys(c);
        #[derive(Clone, Copy, PartialEq)]
        enum How {
            Hold,
            Line,
            Bezier,
        }
        // The segment the frame before lay in: its first key's index, its keys, how it goes between them.
        let (mut i, mut x0, mut y0, mut x1, mut y1, mut how) = (n, f32::INFINITY, 0.0, 0.0, 0.0, How::Hold);
        for j in 0..AHEAD {
            let f = single[j];
            if !(x0 <= f && f < x1) {
                if n < 2 || f <= c.first || c.last <= f {
                    out[j] = self.curve_value(c, cursor, frames[j]);
                    // After its last key a curve that does not go on holds.
                    if f >= c.last && c.flags & LINEAR_EXTRAPOLATION == 0 {
                        let v = out[j];
                        out[j..].fill(v);
                        return;
                    }
                    continue;
                }
                i = if i + 2 < n && x1 <= f && f < fr[i + 2] { i + 1 } else { locate(fr, c.first, c.last, f as f64, cursor) };
                *cursor = i as u32;
                (x0, y0, x1, y1) = (fr[i], va[i], fr[i + 1], va[i + 1]);
                how = if c.flags & DISCRETE != 0 || Self::interp_constant(c, interp, i) {
                    How::Hold
                } else if c.bezier != NO_BEZIER && interp[i] == INTERP_BEZIER {
                    How::Bezier
                } else {
                    How::Line
                };
            }
            let v = if (f - x0).abs() <= KEY_SNAP {
                y0
            } else if (f - x1).abs() <= KEY_SNAP {
                y1
            } else {
                match how {
                    How::Hold => y0,
                    How::Line => y0 + ((f - x0) * (y1 - y0)) / (x1 - x0), // (`fcurve::linear_value`)
                    How::Bezier => {
                        out[j] = self.curve_value(c, cursor, frames[j]);
                        continue;
                    }
                }
            } as f64;
            out[j] = if c.flags & INTEGER != 0 { fcurve::integer_value(v) } else { v };
        }
    }

    /// The drivers the evaluator finishes ([`TransformDriver`]), in the order to run them.
    pub fn transform_drivers(&self) -> &[TransformDriver] {
        &self.transform
    }

    /// Transform driver `i` on `frame`, its `targets` as [`TransformDriver::targets`] names them, into its slot of
    /// `values` (which hold this frame's [`Animation::eval`]). A failing expression leaves the slot.
    pub fn eval_transform_driver(
        &self,
        i: usize,
        state: &mut State,
        frame: f64,
        targets: &[shapes::Target],
        values: &mut [f64],
    ) -> Result<()> {
        let d = &self.deferred[i];
        ensure!(
            targets.len() == self.transform[i].targets.len(),
            "anim: {} takes {} targets, given {}",
            d.what,
            self.transform[i].targets.len(),
            targets.len()
        );
        self.run_driver(d, state, frame, values, targets)
    }

    /// Every variable of every driver Blender runs (not the muted ones, nor those on a path that names nothing), in
    /// (anim, driver, variable) order: where its value on a frame comes from.
    pub fn driver_variables(&self) -> &[DriverVariable] {
        &self.variables
    }

    /// A variable's value on a frame as Blender writes it into `targets[0].value` (32-bit), `values` the frame's
    /// slots; `None` for a [`VarSource::Transform`] (the evaluator's `transform_variable`).
    pub fn variable_value(&self, v: &DriverVariable, values: &[f64]) -> Option<f64> {
        match v.source {
            VarSource::Slot(s) => Some(values[s] as f32 as f64),
            VarSource::Const(c) => Some(c as f32 as f64),
            VarSource::Transform { .. } => None,
        }
    }

    /// Transform driver `driver`'s variable `var` (a [`VarSource::Transform`]) from its targets as
    /// [`Animation::eval_transform_driver`] takes them (32-bit, as Blender stores it).
    pub fn transform_variable_value(&self, driver: usize, var: usize, targets: &[shapes::Target]) -> Result<f64> {
        let d = self.deferred.get(driver).ok_or_else(|| anyhow!("anim: no transform driver {driver}"))?;
        match d.vars.get(var) {
            Some(Var::Transform { first, kind }) => Ok(transform_value(targets, *first, *kind)? as f32 as f64),
            _ => bail!("anim: variable {var} of {} does not read a transform", d.what),
        }
    }

    /// What the store does not compute as Blender does, named.
    pub fn unsupported(&self) -> &[Unsupported] {
        &self.unsupported
    }

    /// What Blender ignores and so does the store: muted curves and drivers, curves without keys, paths that name
    /// nothing.
    pub fn ignored(&self) -> &[String] {
        &self.ignored
    }

    /// How much runs through NLA stacks: (animation data whose NLA runs, their channels, the curves their layers play).
    pub fn nla_size(&self) -> (usize, usize, usize) {
        let channels = self.groups.iter().map(|g| g.channels.len()).sum();
        let curves = self.groups.iter().map(|g| g.table.iter().filter(|&&i| i != NONE).count()).sum();
        (self.groups.len(), channels, curves)
    }

    /// The bytes the store holds besides the scene's key arrays (approximate).
    pub fn memory(&self) -> usize {
        use std::mem::size_of;
        let strings: usize = self.slots.iter().map(|s| s.path.capacity() * 2).sum();
        let bezier_keys: usize = self.beziers.iter().map(|c| c.keys().len() * size_of::<fcurve::Key>()).sum();
        self.slots.len() * (size_of::<Slot>() + size_of::<Write>() + 8 + size_of::<(usize, String, usize)>() + 8)
            + strings
            + self.curves.len() * size_of::<CurveRef>()
            + bezier_keys
            + self.beziers.len() * size_of::<fcurve::Curve>()
            + (self.drivers.len() + self.deferred.len()) * (size_of::<CDriver>() + 64)
            + self.groups.iter().map(|g| g.table.len() * 4 + g.channels.len() * size_of::<NChannel>()).sum::<usize>()
    }

    // --- building -------------------------------------------------------------------------------------------------

    /// An action curve's slot (made if new), `None` when Blender writes nothing from it (noted).
    fn action_curve(&mut self, scene: &Scene, oi: usize, fc: &scene::FCurve) -> Option<usize> {
        let owner = &scene.anim[oi].owner;
        // Made only when noted (most curves are not).
        let at = || format!("{} '{}[{}]'", owner_label(owner), fc.data_path, fc.array_index);
        if fc.mute {
            Arc::make_mut(&mut self.ignored).push(format!("curve on {}: muted", at()));
            return None;
        }
        if fc.keys[1] == 0 {
            if fc.modifiers.is_empty() {
                Arc::make_mut(&mut self.ignored).push(format!("curve on {}: no keys", at()));
            } else {
                self.note(&format!("curve on {}", at()), "modifiers on a curve without keys: not evaluated");
            }
            return None;
        }
        let index = fc.array_index.max(0) as usize;
        let (write, stored) = match property(scene, owner, &fc.data_path, index) {
            Prop::Known(w, stored) => (w, stored),
            prop => self.resolve(&at(), prop)?,
        };
        if fc.modifiers.iter().any(|m| !m.bool("mute").unwrap_or(false)) {
            let kinds: Vec<&str> = fc.modifiers.iter().map(|m| m.kind().unwrap_or("?")).collect();
            self.note(&format!("curve on {}", at()), &format!("modifiers ({}) ignored", kinds.join(", ")));
        }
        Some(self.slot_for(oi, &fc.data_path, index, write, stored))
    }

    /// The NLA of animation data `oi`: its channels (every one its action or a strip on an evaluated track keys),
    /// their slots and curves.
    fn nla_group(&mut self, scene: &Scene, oi: usize, stack: nla::Stack) -> Result<NlaGroup> {
        let ad = &scene.anim[oi];
        let who = owner_label(&ad.owner);
        // Each layer's action: the strips', track by track, then the animation data's own.
        let mut track_base = Vec::new();
        let mut layer_actions: Vec<Option<&scene::Action>> = Vec::new();
        let mut layer_strips: Vec<Option<&scene::NlaStrip>> = Vec::new();
        for t in &ad.nla_tracks {
            track_base.push(layer_actions.len() as u32);
            for st in &t.strips {
                layer_actions.push(st.action.as_deref().map(|n| scene.action(n)).transpose()?);
                layer_strips.push(Some(st));
            }
        }
        layer_actions.push(ad.action.as_deref().map(|n| scene.action(n)).transpose()?);
        layer_strips.push(None);
        let n_layers = layer_actions.len();
        // Every layer's curves by channel (muted and keyless curves play nothing).
        let mut keyed: Vec<HashMap<(&str, usize), usize>> = vec![HashMap::new(); n_layers];
        for (l, act) in layer_actions.iter().enumerate() {
            for &ci in act.map(|a| a.fcurves.as_slice()).unwrap_or(&[]) {
                let fc = &scene.fcurves[ci];
                if !fc.mute && fc.keys[1] > 0 {
                    keyed[l].insert((fc.data_path.as_str(), fc.array_index.max(0) as usize), ci);
                }
            }
        }
        let action_layer = n_layers - 1;
        let writes = |path: &str, index: usize| {
            let key = (path, index);
            stack.writes(keyed[action_layer].contains_key(&key), |t, s| {
                keyed[(track_base[t] + s as u32) as usize].contains_key(&key)
            })
        };
        // The channels, in a fixed order (first seen, layer by layer).
        let mut order: Vec<(&str, usize)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (l, act) in layer_actions.iter().enumerate() {
            for &ci in act.map(|a| a.fcurves.as_slice()).unwrap_or(&[]) {
                let fc = &scene.fcurves[ci];
                let key = (fc.data_path.as_str(), fc.array_index.max(0) as usize);
                if keyed[l].contains_key(&key) && seen.insert(key) {
                    order.push(key);
                }
            }
        }
        let mut channels = Vec::new();
        let mut columns: HashMap<(&str, usize), u32> = HashMap::new();
        let mut width = 0u32;
        let mut quats = std::collections::HashSet::new();
        for &(path, index) in &order {
            let mix = nla::Mix::of_path(path);
            let at = format!("{who} '{path}[{index}]'");
            if mix == nla::Mix::Quaternion {
                if !quats.insert(path) || !(0..4).any(|k| writes(path, k)) {
                    continue;
                }
                let mut slots = [0u32; 4];
                let mut ok = true;
                for k in 0..4 {
                    let at = format!("{who} '{path}[{k}]'");
                    match self.resolve(&at, property(scene, &ad.owner, path, k)) {
                        Some((w, stored)) => slots[k] = self.slot_for(oi, path, k, w, stored) as u32,
                        None => ok = false,
                    }
                }
                if !ok {
                    continue;
                }
                for k in 0..4 {
                    columns.insert((path, k), width + k as u32);
                }
                channels.push(NChannel { slots, n: 4, column: width, default: 1.0, mix });
                width += 4;
                continue;
            }
            if !writes(path, index) {
                continue;
            }
            let Some((w, stored)) = self.resolve(&at, property(scene, &ad.owner, path, index)) else { continue };
            let slot = self.slot_for(oi, path, index, w, stored) as u32;
            let default = match nla::default_of(path, index)
                .or_else(|| custom_default(scene, &ad.owner, path, index))
                .or_else(|| addon_default(scene, &ad.owner, path))
            {
                Some(d) => d,
                None => {
                    let why = if path.ends_with("\"]") {
                        "through the NLA: the property's default is not in the scene file (its stored value is used)"
                    } else {
                        "through the NLA: an add-on property's default (its RNA default, not its ID property's) is not in the scene file (its stored value is used)"
                    };
                    self.note(&at, why);
                    stored
                }
            };
            columns.insert((path, index), width);
            channels.push(NChannel { slots: [slot, 0, 0, 0], n: 1, column: width, default, mix });
            width += 1;
        }
        let width = width as usize;
        let mut table = vec![NONE; n_layers * width];
        for l in 0..n_layers {
            let mut entries: Vec<((&str, usize), usize)> = keyed[l].iter().map(|(k, &v)| (*k, v)).collect();
            entries.sort_unstable_by_key(|e| e.1);
            for (key, ci) in entries {
                let Some(&col) = columns.get(&key) else { continue };
                let ch = channels.iter().find(|c| c.column <= col && col < c.column + c.n as u32).unwrap();
                let slot = ch.slots[(col - ch.column) as usize] as usize;
                let fc = &scene.fcurves[ci];
                match self.curve_ref(scene, ci, slot, curve_kind(fc)) {
                    Ok(c) => {
                        Arc::make_mut(&mut self.curves).push(c);
                        table[l * width + col as usize] = (self.curves.len() - 1) as u32;
                    }
                    Err(e) => {
                        let at = format!("curve on {who} '{}[{}]'", fc.data_path, fc.array_index);
                        self.note(&at, &format!("{e:#}: plays nothing"));
                    }
                }
            }
        }
        let mut controls = vec![[NONE; 2]; n_layers];
        for (l, st) in layer_strips.iter().enumerate() {
            let Some(st) = st else { continue };
            for &ci in &st.fcurves {
                let fc = &scene.fcurves[ci];
                let k = match fc.data_path.as_str() {
                    "strip_time" => 0,
                    "influence" => 1,
                    _ => continue,
                };
                if fc.keys[1] == 0 {
                    continue;
                }
                let c = self.curve_ref(scene, ci, NONE as usize, curve_kind(fc))?;
                Arc::make_mut(&mut self.curves).push(c);
                controls[l][k] = (self.curves.len() - 1) as u32;
            }
        }
        Ok(NlaGroup { stack, track_base, action_layer, channels, width, table, controls })
    }

    fn note(&mut self, what: &str, why: &str) {
        Arc::make_mut(&mut self.unsupported).push(Unsupported { what: what.to_string(), why: why.to_string() });
    }

    /// A resolved property's write and stored value; `None` (noted) when the path names nothing.
    fn resolve(&mut self, at: &str, prop: Prop) -> Option<(Write, f64)> {
        match prop {
            Prop::Known(w, stored) => Some((w, stored)),
            Prop::Missing(why) => {
                Arc::make_mut(&mut self.ignored).push(format!("{at}: {why}"));
                None
            }
            Prop::Unknown(why, stored) => {
                self.note(at, &format!("{why}: written unclamped"));
                Some((Write::Float(-f64::INFINITY, f64::INFINITY), stored.unwrap_or(0.0)))
            }
        }
    }

    fn slot_for(&mut self, owner: usize, path: &str, index: usize, write: Write, stored: f64) -> usize {
        let key = (owner, path.to_string(), index);
        if let Some(&s) = self.by_slot.get(&key) {
            return s;
        }
        let s = self.slots.len();
        Arc::make_mut(&mut self.slots).push(Slot { owner, path: path.to_string(), index });
        Arc::make_mut(&mut self.writes).push(write);
        Arc::make_mut(&mut self.stored).push(stored);
        Arc::make_mut(&mut self.by_slot).insert(key, s);
        s
    }

    fn curve_ref(&mut self, scene: &Scene, ci: usize, slot: usize, kind: ValueKind) -> Result<CurveRef> {
        let fc = &*scene.fcurves[ci];
        // What the curve's record and keys give, made once per record (shared by the scene's versions).
        let fresh;
        let compile = || (kind, CompiledCurve::new(scene, fc, kind).map_err(|e| format!("{e:#}")));
        let mut made = fc.memo.get_or_init(compile);
        if made.0 != kind {
            fresh = compile();
            made = &fresh;
        }
        let c = made.1.as_ref().map_err(|e| anyhow!("{e}"))?;
        let bezier = match &c.bezier {
            Some(b) => {
                Arc::make_mut(&mut self.beziers).push(b.clone());
                (self.beziers.len() - 1) as u32
            }
            None => NO_BEZIER,
        };
        let ext = fc.ext.unwrap_or(0) as u32;
        Ok(CurveRef {
            first: c.first,
            last: c.last,
            start: fc.keys[0] as u32,
            len: fc.keys[1] as u32,
            slot: slot as u32,
            bezier,
            ext,
            flags: c.flags,
            fcurve: ci as u32,
        })
    }

    /// The store of `scene`, a version of this store's scene that differs from it only in the F-curves `curves`
    /// (their keys, handles, extrapolation: each keeps its path, flags and whether it has keys) and in the stored
    /// values of the datablocks whose animation data is `owners` (`Scene::anim` indices, the same in both): what the
    /// store derived from anything else is shared, those curves are compiled again (the same slots, the same places)
    /// and those owners' slots read their stored values again. `None` when it cannot be carried over: a changed
    /// curve the store refused or ignored, or that no longer compiles, a slot whose property is no longer stored the
    /// same way. The caller then builds the store whole.
    pub(crate) fn derive<'b>(&self, scene: &'b Scene, curves: &[usize], owners: &[usize]) -> Option<Animation<'b>> {
        let mut a = Animation {
            scene,
            id: next_id(),
            slots: self.slots.clone(),
            writes: self.writes.clone(),
            stored: self.stored.clone(),
            curves: self.curves.clone(),
            n_action: self.n_action,
            appended: self.appended.clone(),
            beziers: self.beziers.clone(),
            reset: self.reset.clone(),
            drivers: self.drivers.clone(),
            deferred: self.deferred.clone(),
            transform: self.transform.clone(),
            variables: self.variables.clone(),
            max_vars: self.max_vars,
            by_owner: self.by_owner.clone(),
            by_slot: self.by_slot.clone(),
            unsupported: self.unsupported.clone(),
            ignored: self.ignored.clone(),
            groups: self.groups.clone(),
        };
        if !curves.is_empty() {
            let mut changed = vec![false; scene.fcurves.len()];
            for &c in curves {
                changed[c] = true;
            }
            let mut found = vec![false; scene.fcurves.len()];
            let places: Vec<usize> = (0..a.curves.len()).filter(|&i| changed[a.curves[i].fcurve as usize]).collect();
            for i in places {
                let old = a.curves[i];
                let c = a.curve_ref(scene, old.fcurve as usize, old.slot as usize, curve_kind(&scene.fcurves[old.fcurve as usize])).ok()?;
                Arc::make_mut(&mut a.curves)[i] = c;
                found[old.fcurve as usize] = true;
            }
            // A curve with keys the store does not play was refused or ignored: its reason may have changed.
            if curves.iter().any(|&c| !found[c] && scene.fcurves[c].keys[1] > 0) {
                return None;
            }
        }
        for &oi in owners {
            let owner = &scene.anim[oi].owner;
            for s in 0..a.slots.len() {
                if a.slots[s].owner != oi {
                    continue;
                }
                let Prop::Known(w, stored) = property(scene, owner, &a.slots[s].path, a.slots[s].index) else { return None };
                if w != a.writes[s] {
                    return None;
                }
                Arc::make_mut(&mut a.stored)[s] = stored;
            }
        }
        Some(a)
    }

    /// What may differ between `old`'s values and this store's; `None` when that is not known.
    pub(crate) fn changes(&self, old: &Animation) -> Option<StoreChanges> {
        fn one<T>(a: &Arc<Vec<T>>, b: &Arc<Vec<T>>) -> bool {
            Arc::ptr_eq(a, b) || (a.is_empty() && b.is_empty())
        }
        let grown = !Arc::ptr_eq(&self.slots, &old.slots);
        if grown && !self.slots.starts_with(&old.slots)
            || self.writes[..old.writes.len()] != old.writes[..]
            || self.n_action != old.n_action
            || !self.appended.starts_with(&old.appended)
            || self.curves.len() < old.curves.len()
            || !(one(&self.groups, &old.groups) && one(&self.drivers, &old.drivers) && one(&self.deferred, &old.deferred))
        {
            return None;
        }
        let mut c = StoreChanges { everywhere: (old.slots.len()..self.slots.len()).collect(), ..StoreChanges::default() };
        let (keys, was) = (&self.scene.keys, &old.scene.keys);
        let arrays = keys.frame.as_ptr() == was.frame.as_ptr() && keys.value.as_ptr() == was.value.as_ptr();
        let action = |i: usize| i < self.n_action || self.appended.contains(&(i as u32));
        for (i, x) in self.curves.iter().enumerate() {
            let slot = x.slot as usize;
            let Some(y) = old.curves.get(i) else {
                if !action(i) {
                    return None;
                }
                c.everywhere.push(slot);
                continue;
            };
            if x.slot != y.slot || x.fcurve != y.fcurve {
                return None;
            }
            let (a, b) = (&self.scene.fcurves[x.fcurve as usize], &old.scene.fcurves[y.fcurve as usize]);
            if (Arc::ptr_eq(a, b) || a == b) && (arrays || x.flags & y.flags & OWN != 0) {
                continue;
            }
            if !action(i) {
                return None;
            }
            c.curves.push((i, slot));
        }
        if !Arc::ptr_eq(&self.reset, &old.reset) || !Arc::ptr_eq(&self.stored, &old.stored) {
            let other = |&&s: &&u32| {
                let s = s as usize;
                old.stored.get(s).is_none_or(|v| v.to_bits() != self.stored[s].to_bits())
            };
            c.everywhere.extend(self.reset.iter().filter(other).map(|&s| s as usize));
            if self.reset.len() != old.reset.len() && self.reset.iter().filter(|&&s| (s as usize) < old.slots.len()).count() != old.reset.len() {
                return None;
            }
        }
        if !self.drivers.is_empty() {
            let mut on = vec![false; self.slots.len()];
            c.everywhere.iter().chain(c.curves.iter().map(|c| &c.1)).for_each(|&s| on[s] = true);
            for d in self.drivers.iter() {
                if d.vars.iter().any(|v| matches!(v, Var::Slot(s) if on[*s as usize])) && !std::mem::replace(&mut on[d.slot as usize], true) {
                    c.driven.push(d.slot as usize);
                }
            }
        }
        Some(c)
    }

    /// Marks the frames on which action curve `i` (of both stores) gives its slot another value than in `old`.
    pub(crate) fn differs(&self, old: &Animation, i: usize, frames: &[f64], at: &mut [bool]) {
        let (a, b) = (&self.curves[i], &old.curves[i]);
        let w = self.writes[a.slot as usize];
        let (mut ca, mut cb) = (0, 0);
        for (&f, at) in frames.iter().zip(at) {
            if !*at {
                let (x, y) = (self.curve_value(a, &mut ca, f), old.curve_value(b, &mut cb, f));
                *at = w.apply(x).to_bits() != w.apply(y).to_bits();
            }
        }
    }

    /// This store (of `scene`) with the animation data `scene.anim[from..]` taken in, and the curves the actions of
    /// `longer` (animation data, how many its action had) got since: each of a datablock this store
    /// has none of, with at most an action (no NLA, no drivers). Its action's curves are compiled and appended, their
    /// slots appended; nothing this store had moves. `None` when that is not so, when a curve does not compile, or
    /// when taking them in notes something unsupported: the caller then builds the store whole (which numbers the
    /// slots otherwise: the same slots, by key, with the same values).
    pub(crate) fn append(&mut self, scene: &'a Scene, from: usize, longer: &[(usize, usize)]) -> Option<()> {
        self.id = next_id();
        let notes = self.unsupported.len();
        let slots = self.slots.len();
        let first = |oi: usize| longer.iter().find(|l| l.0 == oi).map(|l| l.1);
        for oi in longer.iter().map(|l| l.0).chain(from..scene.anim.len()) {
            let ad = &scene.anim[oi];
            let had = first(oi);
            if !ad.nla_tracks.is_empty() || ad.use_tweak_mode || had.is_none() && (!ad.drivers.is_empty() || self.by_owner.contains_key(&ad.owner)) {
                return None;
            }
            if had.is_none() {
                Arc::make_mut(&mut self.by_owner).insert(ad.owner.clone(), oi);
            }
            let Some(name) = &ad.action else { continue };
            let action = scene.action(name).ok()?;
            if action.use_cyclic && action.use_frame_range {
                return None;
            }
            for &ci in &action.fcurves[had.unwrap_or(0)..] {
                let fc = &scene.fcurves[ci];
                let Some(slot) = self.action_curve(scene, oi, fc) else { continue };
                let c = self.curve_ref(scene, ci, slot, curve_kind(fc)).ok()?;
                Arc::make_mut(&mut self.appended).push(self.curves.len() as u32);
                Arc::make_mut(&mut self.curves).push(c);
            }
        }
        // A driver compiled before reads a property these curves now write as a constant (its target may be an object
        // and the property its data's or its shape keys').
        if self.slots.len() > slots && self.reads_from(scene, slots) {
            return None;
        }
        (self.unsupported.len() == notes).then_some(())
    }

    /// Whether a driver's variable reads a property whose slot is `from` or later.
    fn reads_from(&self, scene: &Scene, from: usize) -> bool {
        let targets = scene.anim.iter().flat_map(|a| &a.drivers).flat_map(|d| &d.variables)
            .filter(|v| v.kind == "SINGLE_PROP").filter_map(|v| v.targets.first());
        for t in targets {
            let Some(collection) = t.id.as_ref().and_then(|id| id_collection(&id.id_type)) else { continue };
            let owner = Owner { collection: collection.into(), name: t.id.as_ref().expect("read above").name.clone(), embedded: None };
            let Ok((owner, path)) = redirect(scene, owner, &t.data_path) else { continue };
            let (path, index) = split_index(&path);
            if self.slot(&owner, path, index).is_some_and(|s| s >= from) {
                return true;
            }
        }
        false
    }

    /// A driver compiled, with the transforms it reads; `None` when Blender would not run it.
    fn compile_driver(
        &mut self,
        scene: &Scene,
        oi: usize,
        di: usize,
        d: &scene::Driver,
        slot: usize,
        at: &str,
    ) -> Result<Option<(CDriver, Vec<TargetRef>)>> {
        let fc = &scene.fcurves[d.fcurve];
        if d.use_self {
            bail!("`use_self` (the expression reads `self`) is not implemented");
        }
        let names: Vec<&str> = d.variables.iter().map(|v| v.name.as_str()).collect();
        let kind = match shapes::DriverType::from_blender(&d.kind, &d.expression)? {
            shapes::DriverType::Average => DKind::Average,
            shapes::DriverType::Sum => DKind::Sum,
            shapes::DriverType::Min => DKind::Min,
            shapes::DriverType::Max => DKind::Max,
            shapes::DriverType::Scripted(e) => {
                // Unknown (`None`: a driver made natively) counts as simple; our parser refuses what it cannot run.
                if d.is_simple_expression == Some(false) {
                    self.note(at,
                        &format!("expression {e:?} is Python's (not Blender's simple evaluator): evaluated by ours"),
                    );
                }
                DKind::Expr(compile(&e, &names)?)
            }
        };
        let mut vars = Vec::new();
        let mut targets = Vec::new();
        for v in &d.variables {
            let var = match v.kind.as_str() {
                "SINGLE_PROP" => {
                    let t = v.targets.first().ok_or_else(|| anyhow!("variable '{}' without a target", v.name))?;
                    self.single_prop(scene, t, &v.name)?
                }
                "TRANSFORMS" | "ROTATION_DIFF" | "LOC_DIFF" => {
                    let first = targets.len();
                    let n = if v.kind == "TRANSFORMS" { 1 } else { 2 };
                    ensure!(v.targets.len() >= n, "variable '{}' has {} targets", v.name, v.targets.len());
                    for t in &v.targets[..n] {
                        let mut r = target_ref(scene, t)?;
                        r.local = v.kind != "ROTATION_DIFF" && t.transform_space == "LOCAL_SPACE";
                        targets.push(r);
                    }
                    let t = &v.targets[0];
                    let kind = match v.kind.as_str() {
                        "TRANSFORMS" => TKind::Channel(
                            shapes::Channel::from_blender(&t.transform_type)?,
                            shapes::ChannelRotation::from_blender(&t.rotation_mode)?,
                            shapes::Space::from_blender(&t.transform_space)?,
                        ),
                        "ROTATION_DIFF" => TKind::RotationDiff,
                        _ => TKind::LocDiff(
                            shapes::Space::from_blender(&t.transform_space)?,
                            shapes::Space::from_blender(&v.targets[1].transform_space)?,
                        ),
                    };
                    Var::Transform { first, kind }
                }
                other => bail!("variable '{}' of type {other} is not implemented", v.name),
            };
            vars.push(var);
        }
        let has_keys = fc.keys[1] > 0;
        let active: Vec<&scene::FModifier> = fc.modifiers.iter().filter(|m| !m.bool("mute").unwrap_or(false)).collect();
        let map = match (has_keys, active.as_slice()) {
            (false, []) => DMap::Pass,
            (false, [m]) if m.kind()? == "GENERATOR" => {
                ensure!(m.str("mode")? == "POLYNOMIAL", "a Generator in mode {} is not implemented", m.str("mode")?);
                ensure!(!m.bool("use_restricted_range")?, "a Generator's restricted range is not implemented");
                ensure!(!m.bool("use_influence")?, "a Generator's influence is not implemented");
                let order = m.i64("poly_order")?.max(0) as usize;
                let mut c = m.f64s("coefficients")?;
                c.truncate(order + 1);
                DMap::Generator(c, m.bool("use_additive")?)
            }
            (true, []) => {
                let c = self.curve_ref(scene, d.fcurve, slot, curve_kind(fc))?;
                Arc::make_mut(&mut self.curves).push(c);
                DMap::Keys(self.curves.len() - 1)
            }
            (_, ms) => {
                let kinds: Vec<&str> = ms.iter().map(|m| m.kind().unwrap_or("?")).collect();
                bail!("driver curve modifiers ({}) with keys {} are not implemented", kinds.join(", "), has_keys)
            }
        };
        let _ = oi;
        Ok(Some((CDriver { origin: (oi as u32, di as u32), slot: slot as u32, what: at.to_string(), kind, vars, map }, targets)))
    }

    /// A `SINGLE_PROP` variable: the slot of the property it reads, else the value the scene file resolved.
    fn single_prop(&mut self, scene: &Scene, t: &scene::DriverTarget, name: &str) -> Result<Var> {
        let id = t.id.as_ref().ok_or_else(|| anyhow!("variable '{name}' has no datablock (Blender: invalid)"))?;
        let collection = id_collection(&id.id_type)
            .ok_or_else(|| anyhow!("variable '{name}' reads a datablock of type {}", id.id_type))?;
        let (owner, path) = redirect(scene, Owner { collection: collection.into(), name: id.name.clone(), embedded: None }, &t.data_path)?;
        let (path, index) = split_index(&path);
        let stored = || -> Result<Var> {
            match &t.value {
                Some(Val::Bool(b)) => Ok(Var::Const(*b as u8 as f64)),
                Some(v @ (Val::Int(_) | Val::Num(_))) => Ok(Var::Const(v.as_f64().unwrap_or(0.0))),
                v => bail!("variable '{name}' reads {:?}, resolved to {v:?} (not a number)", t.data_path),
            }
        };
        if let Some(&o) = self.by_owner.get(&owner) {
            if let Some(&s) = self.by_slot.get(&(o, path.to_string(), index)) {
                return Ok(Var::Slot(s as u32));
            }
        }
        match property(scene, &owner, path, index) {
            Prop::Known(..) => stored(),
            Prop::Missing(why) => bail!("variable '{name}' reads {:?}: {why} (Blender: invalid)", t.data_path),
            Prop::Unknown(why, _) => {
                self.note(&format!("variable '{name}' reading {} '{}' {:?}", owner.collection, owner.name, t.data_path),
                    &format!("{why}: read as the value the scene file holds"),
                );
                stored()
            }
        }
    }

    /// [`Animation::variables`]: the compiled drivers' variables as they read them, a refused driver's as the scene
    /// file resolved them (a variable without a number there left out); in (anim, driver, variable) order.
    fn list_variables(&mut self, refused: &[(usize, usize, &scene::Driver)]) {
        let mut out = Vec::new();
        for d in self.drivers.iter() {
            for (k, v) in d.vars.iter().enumerate() {
                let source = match *v {
                    Var::Slot(s) => VarSource::Slot(s as usize),
                    Var::Const(c) => VarSource::Const(c),
                    Var::Transform { .. } => unreachable!("a driver reading a transform is deferred"),
                };
                out.push(DriverVariable { anim: d.origin.0 as usize, driver: d.origin.1 as usize, var: k, source });
            }
        }
        for (i, d) in self.deferred.iter().enumerate() {
            for (k, v) in d.vars.iter().enumerate() {
                let source = match *v {
                    Var::Slot(s) => VarSource::Slot(s as usize),
                    Var::Const(c) => VarSource::Const(c),
                    Var::Transform { .. } => VarSource::Transform { driver: i, var: k },
                };
                out.push(DriverVariable { anim: d.origin.0 as usize, driver: d.origin.1 as usize, var: k, source });
            }
        }
        for &(oi, di, d) in refused {
            for (k, v) in d.variables.iter().enumerate() {
                let c = match v.targets.first().and_then(|t| t.value.as_ref()) {
                    Some(Val::Bool(b)) => Some(*b as u8 as f64),
                    v => v.and_then(Val::as_f64),
                };
                if let Some(c) = c {
                    out.push(DriverVariable { anim: oi, driver: di, var: k, source: VarSource::Const(c) });
                }
            }
        }
        out.sort_by_key(|v| (v.anim, v.driver, v.var));
        self.variables = Arc::new(out);
    }

    /// Topological order of the drivers among themselves; those reading transforms (or their slots) deferred.
    fn order_drivers(&mut self, compiled: Vec<(CDriver, Vec<TargetRef>)>) -> Result<()> {
        let n = compiled.len();
        let mut driver_of = HashMap::new();
        for (i, (d, _)) in compiled.iter().enumerate() {
            driver_of.insert(d.slot, i);
        }
        // 0 unvisited, 1 on the stack, 2 done.
        let mut mark = vec![0u8; n];
        let mut order = Vec::with_capacity(n);
        for root in 0..n {
            if mark[root] != 0 {
                continue;
            }
            let mut stack: Vec<(usize, usize)> = vec![(root, 0)];
            mark[root] = 1;
            while let Some(&mut (i, ref mut next)) = stack.last_mut() {
                let deps = &compiled[i].0.vars;
                let mut pushed = false;
                while *next < deps.len() {
                    let v = &deps[*next];
                    *next += 1;
                    if let Var::Slot(s) = v {
                        if let Some(&j) = driver_of.get(s) {
                            match mark[j] {
                                0 => {
                                    mark[j] = 1;
                                    stack.push((j, 0));
                                    pushed = true;
                                    break;
                                }
                                1 => {
                                    let from = stack.iter().position(|&(k, _)| k == j).unwrap();
                                    let cycle: Vec<&str> =
                                        stack[from..].iter().map(|&(k, _)| compiled[k].0.what.as_str()).collect();
                                    bail!("anim: drivers in a cycle: {}", cycle.join(" -> "));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if !pushed {
                    mark[i] = 2;
                    order.push(i);
                    stack.pop();
                }
            }
        }
        let mut deferred_slot = HashMap::new();
        let mut compiled: Vec<Option<(CDriver, Vec<TargetRef>)>> = compiled.into_iter().map(Some).collect();
        for i in order {
            let (d, targets) = compiled[i].take().unwrap();
            let defer = d.vars.iter().any(|v| match v {
                Var::Transform { .. } => true,
                Var::Slot(s) => deferred_slot.contains_key(s),
                Var::Const(_) => false,
            });
            if defer {
                deferred_slot.insert(d.slot, ());
                self.note(&d.what, DEFERRED);
                let reads = d.vars.iter().filter_map(|v| if let Var::Slot(s) = v { Some(*s as usize) } else { None }).collect();
                Arc::make_mut(&mut self.transform).push(TransformDriver { slot: d.slot as usize, what: d.what.clone(), targets, reads });
                Arc::make_mut(&mut self.deferred).push(d);
            } else {
                Arc::make_mut(&mut self.drivers).push(d);
            }
        }
        Ok(())
    }

    // --- evaluating -----------------------------------------------------------------------------------------------

    fn eval_group(&self, g: &NlaGroup, plan: &mut nla::Plan, cursor: &mut [u32], frame: f64, values: &mut [f64]) {
        let control = |i: u32, c: f64, cursor: &mut [u32]| {
            (i != NONE).then(|| self.curve_value(&self.curves[i as usize], &mut cursor[i as usize], c))
        };
        g.stack.plan(
            frame,
            |t, s, c| {
                let [time, influence] = g.controls[(g.track_base[t] + s as u32) as usize];
                nla::Controls { time: control(time, c, cursor), influence: control(influence, c, cursor) }
            },
            plan,
        );
        let layer_of = |l: &nla::Layer| match g.track_base.get(l.track) {
            Some(&base) => (base + l.strip as u32) as usize,
            None => g.action_layer,
        };
        for ch in &g.channels {
            if ch.n == 1 {
                let col = ch.column as usize;
                let v = plan.value(ch.default, ch.mix, |l| {
                    let i = g.table[layer_of(l) * g.width + col];
                    (i != NONE).then(|| self.curve_value(&self.curves[i as usize], &mut cursor[i as usize], l.action_frame))
                });
                let s = ch.slots[0] as usize;
                values[s] = self.writes[s].apply(v);
            } else {
                let q = plan.quaternion(|l| {
                    let row = layer_of(l) * g.width + ch.column as usize;
                    std::array::from_fn(|k| {
                        let i = g.table[row + k];
                        (i != NONE).then(|| self.curve_value(&self.curves[i as usize], &mut cursor[i as usize], l.action_frame))
                    })
                });
                for k in 0..4 {
                    let s = ch.slots[k] as usize;
                    values[s] = self.writes[s].apply(q[k]);
                }
            }
        }
    }

    /// Whether key `i` of curve `c` (its codes `interp`) is constant.
    #[inline]
    fn interp_constant(c: &CurveRef, interp: &[u8], i: usize) -> bool {
        if c.flags & (ALL_LINEAR | ALL_CONSTANT) != 0 { c.flags & ALL_CONSTANT != 0 } else { interp[i] == INTERP_CONSTANT }
    }

    /// Curve `c`'s keys.
    #[inline]
    fn keys(&self, c: &CurveRef) -> (&[f32], &[f32], &[u8], &[[f32; 7]]) {
        if c.flags & OWN != 0
            && let Some(k) = &self.scene.fcurves[c.fcurve as usize].own
        {
            return (&k.frame, &k.value, &k.interp, &k.ext_f32);
        }
        let (k, s, n) = (&self.scene.keys, c.start as usize, c.len as usize);
        (&k.frame[s..s + n], &k.value[s..s + n], &k.interp[s..s + n], &k.ext_f32[c.ext as usize..])
    }

    #[inline]
    fn curve_value(&self, c: &CurveRef, cursor: &mut u32, frame: f64) -> f64 {
        // Blender evaluates a curve at a 32-bit frame.
        let frame = frame as f32 as f64;
        let n = c.len as usize;
        let (fr, va, interp, ext) = self.keys(c);
        let v = if n < 2 || frame <= c.first as f64 || c.last as f64 <= frame {
            let before = frame <= c.first as f64;
            let e = if before { 0 } else { n - 1 };
            if c.bezier != NO_BEZIER
                && c.flags & (LINEAR_EXTRAPOLATION | DISCRETE) == LINEAR_EXTRAPOLATION
                && interp[e] == INTERP_BEZIER
            {
                // Along the end key's handle.
                return self.beziers[c.bezier as usize].eval(frame);
            }
            let hold = c.flags & LINEAR_EXTRAPOLATION == 0
                || c.flags & DISCRETE != 0
                || n < 2
                || Self::interp_constant(c, interp, e);
            if hold {
                va[e] as f64
            } else {
                let o = if before { 1 } else { n - 2 };
                fcurve::extrapolated_value(frame, [fr[e] as f64, va[e] as f64], [fr[o] as f64, va[o] as f64])
            }
        } else {
            let i = locate(fr, c.first, c.last, frame, cursor);
            let f = frame as f32;
            if (f - fr[i]).abs() <= KEY_SNAP {
                va[i] as f64
            } else if (f - fr[i + 1]).abs() <= KEY_SNAP {
                va[i + 1] as f64
            } else if c.flags & DISCRETE != 0 || Self::interp_constant(c, interp, i) {
                va[i] as f64
            } else if c.bezier != NO_BEZIER && interp[i] == INTERP_BEZIER {
                let (ha, hb) = (&ext[i], &ext[i + 1]);
                let p = |x: f32, y: f32| [x as f64, y as f64];
                match bezier_segment(
                    p(fr[i], va[i]),
                    p(ha[2], ha[3]),
                    p(hb[0], hb[1]),
                    p(fr[i + 1], va[i + 1]),
                    frame,
                ) {
                    Some(v) => v,
                    None => return self.beziers[c.bezier as usize].eval(frame),
                }
            } else {
                // In 32 bits as Blender (its result can be an ulp off the nearest float to the exact value, which
                // `floor`, `ceil`, `int` in an expression can show).
                fcurve::linear_value(frame, [fr[i] as f64, va[i] as f64], [fr[i + 1] as f64, va[i + 1] as f64])
            }
        };
        if c.flags & INTEGER != 0 {
            fcurve::integer_value(v)
        } else {
            v
        }
    }

    fn run_driver(
        &self,
        d: &CDriver,
        state: &mut State,
        frame: f64,
        values: &mut [f64],
        targets: &[shapes::Target],
    ) -> Result<()> {
        let n = d.vars.len();
        for (k, v) in d.vars.iter().enumerate() {
            let x = match v {
                Var::Slot(s) => values[*s as usize],
                Var::Const(c) => *c,
                Var::Transform { first, kind } => transform_value(targets, *first, *kind)?,
            };
            state.scratch[k] = x as f32 as f64;
        }
        let xs = &state.scratch[..n];
        let value = match &d.kind {
            DKind::Average | DKind::Sum => {
                if n == 0 {
                    0.0
                } else {
                    let sum = xs.iter().fold(0.0f32, |s, &x| s + x as f32) as f64;
                    if matches!(d.kind, DKind::Average) { sum / n as f64 } else { sum }
                }
            }
            DKind::Min => xs.iter().copied().reduce(f64::min).unwrap_or(0.0),
            DKind::Max => xs.iter().copied().reduce(f64::max).unwrap_or(0.0),
            // Blender flags the driver invalid and its value is 0.
            DKind::Expr(e) => e.eval(xs, frame).unwrap_or(0.0),
        } as f32 as f64;
        let mapped = match &d.map {
            DMap::Pass => value,
            DMap::Generator(c, additive) => shapes::generator(value, c, *additive),
            DMap::Keys(ci) => {
                let c = &self.curves[*ci];
                self.curve_value(c, &mut state.cursor[*ci], value)
            }
        };
        values[d.slot as usize] = self.writes[d.slot as usize].apply(mapped);
        Ok(())
    }
}

/// A Bezier segment from key `a` (right handle `ar`) to key `b` (left handle `bl`) at `frame` (strictly between
/// the keys), as the `fcurve` module computes it, when the segment's time is monotone (its time control points in
/// order, the handles fitted to the span): then the time cubic has one root in [0, 1], found by Newton's method
/// kept inside a bisection bracket (a few steps, where the module's bisection takes ~100). `None` otherwise (the
/// module then decides which root Blender takes).
fn bezier_segment(a: [f64; 2], ar: [f64; 2], bl: [f64; 2], b: [f64; 2], frame: f64) -> Option<f64> {
    let (lo, hi) = [ar[1], bl[1], b[1]].iter().fold((a[1], a[1]), |(l, h), &y| (l.min(y), h.max(y)));
    if hi - lo < f32::EPSILON as f64 {
        return Some(a[1]);
    }
    let span = b[0] - a[0];
    let fit = |h: [f64; 2]| {
        let s = if h[0].abs() > span { span / h[0].abs() } else { 1.0 };
        [h[0] * s, h[1] * s]
    };
    let out = fit([ar[0] - a[0], ar[1] - a[1]]);
    let inn = fit([bl[0] - b[0], bl[1] - b[1]]);
    let xs = [a[0], a[0] + out[0], b[0] + inn[0], b[0]];
    if !(xs[0] <= xs[1] && xs[1] <= xs[3] && xs[0] <= xs[2] && xs[2] <= xs[3]) {
        return None;
    }
    // x(t) - frame in the power basis, its coefficients rounded as Blender forms them (32-bit), and its derivative.
    let c = fcurve::bezier_time_cubic(frame, a[0], ar[0], bl[0], b[0]);
    let f = |t: f64| ((c[3] * t + c[2]) * t + c[1]) * t + c[0];
    let df = |t: f64| (3.0 * c[3] * t + 2.0 * c[2]) * t + c[1];
    if !(f(0.0) < 0.0 && f(1.0) > 0.0) {
        return None;
    }
    // Where the time nearly stands still (its slope near 0 inside the segment), the 32-bit coefficients can give
    // close roots, of which Blender takes a particular one: the module decides.
    let mut slope_min = df(0.0).min(df(1.0));
    if c[3] != 0.0 {
        let v = -c[2] / (3.0 * c[3]);
        if (0.0..=1.0).contains(&v) {
            slope_min = slope_min.min(df(v));
        }
    }
    if slope_min <= 1e-3 * (c[1].abs() + c[2].abs() + c[3].abs()) {
        return None;
    }
    let (mut l, mut h) = (0.0f64, 1.0f64);
    let mut t = (frame - xs[0]) / (xs[3] - xs[0]);
    for _ in 0..100 {
        let v = f(t);
        if v == 0.0 {
            break;
        }
        if v < 0.0 {
            l = t;
        } else {
            h = t;
        }
        let d = df(t);
        let mut next = if d > 0.0 { t - v / d } else { f64::NAN };
        if !(next > l && next < h) {
            next = 0.5 * (l + h);
        }
        if (next - t).abs() <= 1e-15 || h - l <= 1e-15 {
            t = next;
            break;
        }
        t = next;
    }
    Some(fcurve::bezier_value_at(t, a, ar, bl, b))
}

/// An animation data's NLA stack; an `Err` names what `nla` does not evaluate (the strip, the track).
fn stack_of(scene: &Scene, ad: &scene::AnimData) -> Result<nla::Stack> {
    let mut tracks = Vec::new();
    for t in &ad.nla_tracks {
        let mut strips = Vec::new();
        for st in &t.strips {
            let mods: Vec<&str> = st.modifiers.iter().map(|m| m.kind().unwrap_or("?")).collect();
            let strip = (|| -> Result<nla::Strip> {
                nla::Strip::check(&st.kind, &mods)?;
                Ok(nla::Strip {
                    frame_start: st.frame_start,
                    frame_end: st.frame_end,
                    action_start: st.action_frame_start,
                    action_end: st.action_frame_end,
                    scale: st.scale,
                    repeat: st.repeat,
                    blend: nla::Blend::from_blender(&st.blend_type)?,
                    extrapolation: nla::Extrapolation::from_blender(&st.extrapolation)?,
                    blend_in: st.blend_in,
                    blend_out: st.blend_out,
                    animated_influence: st.use_animated_influence,
                    animated_time: st.use_animated_time,
                    animated_time_cyclic: st.use_animated_time_cyclic,
                    reverse: st.use_reverse,
                    mute: st.mute,
                })
            })()
            .map_err(|e| anyhow!("NLA strip '{}' of track '{}': {e:#}", st.name, t.name))?;
            strips.push(strip);
        }
        tracks.push(nla::Track { strips, mute: t.mute, solo: t.is_solo });
    }
    let action = match &ad.action {
        Some(name) => {
            let action = scene.action(name)?;
            let ranges = action.fcurves.iter().filter_map(|&ci| {
                let fc = &scene.fcurves[ci];
                let k = scene.curve_keys(fc);
                (!fc.mute && !k.is_empty()).then(|| (k.frame[0] as f64, k.frame[k.len() - 1] as f64))
            });
            match nla::action_range(ranges) {
                Some(range) => Some(nla::ActionLayer {
                    blend: nla::Blend::from_blender(&ad.action_blend_type)?,
                    influence: ad.action_influence,
                    extrapolation: nla::Extrapolation::from_blender(&ad.action_extrapolation)?,
                    range,
                }),
                None => None,
            }
        }
        None => None,
    };
    nla::Stack::new(tracks, action, ad.use_nla, ad.use_tweak_mode)
}

fn transform_value(targets: &[shapes::Target], first: usize, kind: TKind) -> Result<f64> {
    let var = match kind {
        TKind::Channel(channel, rotation, space) => {
            return shapes::transform_channel(&targets[first], channel, rotation, space);
        }
        TKind::RotationDiff => shapes::VariableKind::RotationDiff(
            Box::new(targets[first].clone()),
            Box::new(targets[first + 1].clone()),
        ),
        TKind::LocDiff(sa, sb) => shapes::VariableKind::LocDiff(
            (Box::new(targets[first].clone()), sa),
            (Box::new(targets[first + 1].clone()), sb),
        ),
    };
    shapes::variable_value(&shapes::Variable { name: String::new(), kind: var })
}

/// The last key at or before `frame`, given `fr[0] < frame < fr[n - 1]`; `cursor` holds the last answer.
#[inline]
fn locate(fr: &[f32], first: f32, last: f32, frame: f64, cursor: &mut u32) -> usize {
    let n = fr.len();
    let i = (*cursor as usize).min(n - 2);
    let at = |i: usize| fr[i] as f64;
    let i = if at(i) <= frame && frame < at(i + 1) {
        i
    } else if at(i + 1) <= frame && i + 2 < n && frame < at(i + 2) {
        i + 1
    } else {
        let guess = ((frame - first as f64) / (last as f64 - first as f64) * (n - 1) as f64) as usize;
        gallop(fr, frame, guess.min(n - 2))
    };
    *cursor = i as u32;
    i
}

/// `locate` from a guess: gallop to a bracket `fr[lo] <= frame < fr[hi]`, then bisect.
fn gallop(fr: &[f32], frame: f64, g: usize) -> usize {
    let n = fr.len();
    let at = |i: usize| fr[i] as f64;
    let (mut lo, mut hi);
    if at(g) <= frame {
        lo = g;
        let mut step = 1;
        loop {
            let h = lo + step;
            if h >= n - 1 {
                hi = n - 1;
                break;
            }
            if frame < at(h) {
                hi = h;
                break;
            }
            lo = h;
            step *= 2;
        }
    } else {
        hi = g;
        let mut step = 1;
        loop {
            if hi <= step {
                lo = 0;
                break;
            }
            let l = hi - step;
            if at(l) <= frame {
                lo = l;
                break;
            }
            hi = l;
            step *= 2;
        }
    }
    while hi - lo > 1 {
        let m = (lo + hi) / 2;
        if at(m) <= frame {
            lo = m;
        } else {
            hi = m;
        }
    }
    lo
}

/// The flags Blender keeps on a curve from its property (the scene file's, measured there by evaluating the curve).
fn curve_kind(fc: &scene::FCurve) -> ValueKind {
    ValueKind { discrete: fc.discrete.unwrap_or(false), integer: fc.integer.unwrap_or(false) }
}

fn owner_label(o: &Owner) -> String {
    match &o.embedded {
        Some(e) => format!("{} '{}' ({e})", o.collection, o.name),
        None => format!("{} '{}'", o.collection, o.name),
    }
}

fn id_collection(id_type: &str) -> Option<&'static str> {
    Some(match id_type {
        "OBJECT" => "objects",
        "KEY" => "shape_keys",
        "MESH" => "meshes",
        "CURVE" => "curves",
        "CAMERA" => "cameras",
        "LIGHT" => "lights",
        "MATERIAL" => "materials",
        "ARMATURE" => "armatures",
        "SCENE" => "scenes",
        "NODETREE" => "node_groups",
        "WORLD" => "worlds",
        "TEXTURE" => "textures",
        "LATTICE" => "lattices",
        _ => return None,
    })
}

/// A path through a datablock pointer (`data.`, `shape_keys.`, `node_tree.`) as the pointed datablock's own.
fn redirect(scene: &Scene, mut owner: Owner, path: &str) -> Result<(Owner, String)> {
    let mut path = path.to_string();
    loop {
        if owner.collection == "objects" && owner.embedded.is_none() {
            if let Some(rest) = path.strip_prefix("data.") {
                let o = scene.object(&owner.name)?;
                let data = o.data.clone().ok_or_else(|| anyhow!("object '{}' has no data", owner.name))?;
                let collection = match o.kind.as_str() {
                    "MESH" => "meshes",
                    "CURVE" | "SURFACE" | "FONT" => "curves",
                    "CAMERA" => "cameras",
                    "ARMATURE" => "armatures",
                    "LIGHT" => "lights",
                    k => bail!("object '{}' of type {k}: its data's paths are not implemented", owner.name),
                };
                owner = Owner { collection: collection.into(), name: data, embedded: None };
                path = rest.to_string();
                continue;
            }
        }
        if matches!(owner.collection.as_str(), "meshes" | "curves") && owner.embedded.is_none() {
            if let Some(rest) = path.strip_prefix("shape_keys.") {
                let key = if owner.collection == "meshes" {
                    scene.mesh(&owner.name)?.shape_keys.clone()
                } else {
                    scene.curve(&owner.name)?.shape_keys.clone()
                };
                let key = key.ok_or_else(|| anyhow!("{} '{}' has no shape keys", owner.collection, owner.name))?;
                owner = Owner { collection: "shape_keys".into(), name: key, embedded: None };
                path = rest.to_string();
                continue;
            }
        }
        if owner.embedded.is_none() && matches!(owner.collection.as_str(), "materials" | "worlds" | "lights" | "scenes")
        {
            if let Some(rest) = path.strip_prefix("node_tree.") {
                owner.embedded = Some("node_tree".into());
                path = rest.to_string();
                continue;
            }
        }
        return Ok((owner, path));
    }
}

/// `location[1]` as (`location`, 1); a path without a trailing index as index 0.
fn split_index(path: &str) -> (&str, usize) {
    if let Some(open) = path.strip_suffix(']').and_then(|p| p.rfind('[').map(|i| (p, i))) {
        let (p, i) = open;
        if let Ok(n) = p[i + 1..].parse::<usize>() {
            return (&path[..i], n);
        }
    }
    (path, 0)
}

// --- properties -------------------------------------------------------------------------------------------------

/// What a path names.
enum Prop {
    /// A stored property: how it is written, its stored value.
    Known(Write, f64),
    /// Nothing (a deleted bone): Blender ignores the curve.
    Missing(String),
    /// Something the store's table does not know (its range, or whether it is stored at all).
    Unknown(String, Option<f64>),
}

#[derive(Debug, PartialEq)]
enum Seg<'p> {
    Name(&'p str),
    Key(String),
    Index(usize),
}

/// An RNA path's segments: names, `["key"]`, `[index]`.
fn parse_path(p: &str) -> Option<Vec<Seg<'_>>> {
    let b = p.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        match b[i] {
            b'.' if !out.is_empty() => i += 1,
            b'[' if i + 1 < b.len() && b[i + 1] == b'"' => {
                let mut s = String::new();
                let mut j = i + 2;
                loop {
                    let c = *b.get(j)?;
                    if c == b'\\' {
                        s.push(*b.get(j + 1)? as char);
                        j += 2;
                    } else if c == b'"' {
                        break;
                    } else {
                        // A multi-byte character: copy its bytes whole.
                        let len = utf8_len(c);
                        s.push_str(std::str::from_utf8(b.get(j..j + len)?).ok()?);
                        j += len;
                    }
                }
                if b.get(j + 1) != Some(&b']') {
                    return None;
                }
                out.push(Seg::Key(s));
                i = j + 2;
            }
            b'[' => {
                let end = p[i..].find(']')? + i;
                out.push(Seg::Index(p[i + 1..end].trim().parse().ok()?));
                i = end + 1;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                out.push(Seg::Name(&p[start..i]));
            }
            _ => return None,
        }
    }
    Some(out)
}

fn utf8_len(c: u8) -> usize {
    match c {
        0xF0..=0xFF => 4,
        0xE0..=0xEF => 3,
        0xC0..=0xDF => 2,
        _ => 1,
    }
}

/// The float properties whose hard range clamps a write, by the datablock collection (measured in Blender's RNA by
/// `tests/blender/anim_cases.py`: `tests/anim.rs` checks each). A float of an owner listed here and not named is
/// unbounded only if listed with infinite bounds; others are [`Prop::Unknown`].
pub const FLOAT_RANGES: &[(&str, &str, f64, f64)] = &[
    ("objects", "location", -FLT_MAX, FLT_MAX),
    ("objects", "rotation_euler", -FLT_MAX, FLT_MAX),
    ("objects", "rotation_quaternion", -FLT_MAX, FLT_MAX),
    ("objects", "rotation_axis_angle", -FLT_MAX, FLT_MAX),
    ("objects", "scale", -FLT_MAX, FLT_MAX),
    ("objects", "delta_location", -FLT_MAX, FLT_MAX),
    ("objects", "delta_rotation_euler", -FLT_MAX, FLT_MAX),
    ("objects", "delta_rotation_quaternion", -FLT_MAX, FLT_MAX),
    ("objects", "delta_scale", -FLT_MAX, FLT_MAX),
    ("objects", "empty_display_size", 0.0001, 1000.0),
    ("pose_bones", "location", -FLT_MAX, FLT_MAX),
    ("pose_bones", "rotation_euler", -FLT_MAX, FLT_MAX),
    ("pose_bones", "rotation_quaternion", -FLT_MAX, FLT_MAX),
    ("pose_bones", "rotation_axis_angle", -FLT_MAX, FLT_MAX),
    ("pose_bones", "scale", -FLT_MAX, FLT_MAX),
    ("constraints", "influence", 0.0, 1.0),
    // Follow Path's: `offset_factor` is written unclamped (its [0, 1] is a soft range: keyed -0.5 and 1.5 hold),
    // `offset` within MINAFRAME..MAXFRAME; a curve's `eval_time` (unbounded).
    ("constraints", "offset_factor", -FLT_MAX, FLT_MAX),
    ("constraints", "offset", -1048574.0, 1048574.0),
    ("curves", "eval_time", -FLT_MAX, FLT_MAX),
    ("modifiers", "eval_frame", 0.0, 1048574.0),
    ("cameras", "dof.focus_distance", 0.0, FLT_MAX),
    ("cameras", "dof.aperture_fstop", 0.0, FLT_MAX),
    ("cameras", "lens", 1.0, FLT_MAX),
    ("cameras", "clip_start", 1e-6, FLT_MAX),
    ("cameras", "clip_end", 1e-6, FLT_MAX),
    ("cameras", "shift_x", -FLT_MAX, FLT_MAX),
    ("cameras", "shift_y", -FLT_MAX, FLT_MAX),
    ("cameras", "sensor_width", 1.0, FLT_MAX),
    ("cameras", "sensor_height", 1.0, FLT_MAX),
    ("cameras", "ortho_scale", 0.0, FLT_MAX),
    ("curves", "bevel_depth", -FLT_MAX, FLT_MAX),
    ("lights", "energy", -FLT_MAX, FLT_MAX),
    ("lights", "color", 0.0, FLT_MAX),
    ("materials", "diffuse_color", 0.0, FLT_MAX),
    ("curves", "extrude", 0.0, FLT_MAX),
    ("curves", "bevel_factor_end", 0.0, 1.0),
    ("spline_points", "co", -FLT_MAX, FLT_MAX),
    ("bezier_points", "co", -FLT_MAX, FLT_MAX),
    ("bezier_points", "handle_left", -FLT_MAX, FLT_MAX),
    ("bezier_points", "handle_right", -FLT_MAX, FLT_MAX),
];

/// The enum properties the store knows, with their items' values (Blender's RNA).
const ENUMS: &[(&str, &str, &[(&str, i64)])] = &[(
    "objects",
    "empty_display_type",
    &[
        ("PLAIN_AXES", 1),
        ("ARROWS", 2),
        ("SINGLE_ARROW", 3),
        ("CIRCLE", 4),
        ("CUBE", 5),
        ("SPHERE", 6),
        ("CONE", 7),
        ("IMAGE", 8),
    ],
)];

const BOOLS: &[(&str, &str)] = &[("objects", "hide_render"), ("objects", "hide_viewport"), ("objects", "hide_select")];

/// Add-on properties (registered by an add-on, stored as ID properties once set) the store knows: their kind, path,
/// write and default (the add-on's; what the property holds before anything sets it, and the NLA's default). Both
/// listed here have update callbacks that run only on a UI or Python write, never on a frame change: keyed, they
/// change nothing else.
const ADDON: &[(&str, &[&str], Write, f64)] = &[
    ("pose_bones", &["mmd_ik_toggle"], Write::Bool, 1.0),
    ("objects", &["mmd_root", "show_meshes"], Write::Bool, 1.0),
];

/// An add-on property by its owner's kind and its path's names: its write, its stored value (`custom`'s, else the
/// add-on's default) and its default.
fn addon(kind: &str, segs: &[Seg], custom: &scene::Props) -> Option<(Write, f64, f64)> {
    let names: Vec<&str> = segs.iter().map(|s| if let Seg::Name(n) = s { *n } else { "" }).collect();
    let &(_, _, write, default) = ADDON.iter().find(|a| a.0 == kind && a.1 == names.as_slice())?;
    let mut v = custom.0.get(names[0]);
    for n in &names[1..] {
        v = v.and_then(|x| x.get(*n));
    }
    let stored = match v {
        Some(Val::Bool(b)) => *b as u8 as f64,
        v => v.and_then(Val::as_f64).unwrap_or(default),
    };
    Some((write, stored, default))
}

/// The add-on default of the property `path` of `owner` names, if it is one the store knows.
fn addon_default(scene: &Scene, owner: &Owner, path: &str) -> Option<f64> {
    if owner.collection != "objects" || owner.embedded.is_some() {
        return None;
    }
    let segs = parse_path(path)?;
    let o = scene.object(&owner.name).ok()?;
    match segs.as_slice() {
        [Seg::Name("pose"), Seg::Name("bones"), Seg::Key(b), rest @ ..] => {
            let pb = o.pose.as_ref()?.bone(b)?;
            addon("pose_bones", rest, &pb.custom).map(|a| a.2)
        }
        segs => addon("objects", segs, &o.custom).map(|a| a.2),
    }
}

fn float_range(kind: &str, name: &str) -> Option<(f64, f64)> {
    FLOAT_RANGES.iter().find(|r| r.0 == kind && r.1 == name).map(|r| (r.2, r.3))
}

fn float(kind: &str, name: &str, stored: Option<f64>) -> Prop {
    match float_range(kind, name) {
        Some((lo, hi)) => Prop::Known(Write::Float(lo, hi), stored.unwrap_or(0.0)),
        None => Prop::Unknown(format!("{kind} property '{name}' is not in the store's table"), stored),
    }
}

/// An array channel of a transform (`location`...) with its stored value.
fn channel(kind: &str, name: &str, index: usize, arrays: &[(&str, &[f64])]) -> Option<Prop> {
    let (_, a) = arrays.iter().find(|(n, _)| *n == name)?;
    Some(match a.get(index) {
        Some(&v) => float(kind, name, Some(v)),
        None => Prop::Missing(format!("'{name}' has no index {index}")),
    })
}

/// A custom (ID) property: its type from the stored value, its range from its UI data.
fn custom(props: &scene::Props, ranges: Option<&HashMap<String, [f64; 2]>>, key: &str, index: usize) -> Prop {
    let Some(v) = props.0.get(key) else { return Prop::Missing(format!("no custom property '{key}'")) };
    let (v, array) = match v {
        Val::List(a) => match a.get(index) {
            Some(x) => (x, true),
            None => return Prop::Missing(format!("custom property '{key}' has no index {index}")),
        },
        v => (v, false),
    };
    let _ = array;
    let range = ranges.and_then(|r| r.get(key)).copied();
    match v {
        Val::Bool(b) => Prop::Known(Write::Bool, *b as u8 as f64),
        Val::Int(n) => {
            let [lo, hi] = range.unwrap_or([i32::MIN as f64, i32::MAX as f64]);
            Prop::Known(Write::Int(lo, hi), *n as f64)
        }
        Val::Num(n) => {
            let [lo, hi] = range.unwrap_or([-FLT_MAX, FLT_MAX]);
            Prop::Known(Write::Float(lo, hi), *n)
        }
        other => Prop::Missing(format!("custom property '{key}' holds {other} (not a number)")),
    }
}

/// What `path` (and `index`) of the datablock `owner` names.
fn property(scene: &Scene, owner: &Owner, path: &str, index: usize) -> Prop {
    let Some(segs) = parse_path(path) else { return Prop::Unknown(format!("path {path:?} not parsed"), None) };
    let unknown = || Prop::Unknown(format!("{} path {path:?} is not in the store's table", owner.collection), None);
    match (owner.collection.as_str(), owner.embedded.as_deref()) {
        ("objects", None) => {
            let Ok(o) = scene.object(&owner.name) else {
                return Prop::Missing(format!("no object '{}'", owner.name));
            };
            object_property(scene, o, &segs, index).unwrap_or_else(unknown)
        }
        ("shape_keys", None) => {
            let Ok(k) = scene.shape_keys_named(&owner.name) else {
                return Prop::Missing(format!("no shape keys '{}'", owner.name));
            };
            match segs.as_slice() {
                [Seg::Name("key_blocks"), Seg::Key(b), Seg::Name("value")] => {
                    match k.blocks.iter().find(|x| &x.name == b) {
                        Some(x) => Prop::Known(Write::Float(x.slider_min, x.slider_max), x.value),
                        None => Prop::Missing(format!("no shape key '{b}'")),
                    }
                }
                [Seg::Key(c)] => custom(&k.custom, Some(&k.custom_ranges), c, index),
                _ => unknown(),
            }
        }
        ("cameras", None) => {
            let Ok(c) = scene.camera(&owner.name) else {
                return Prop::Missing(format!("no camera '{}'", owner.name));
            };
            match segs.as_slice() {
                [Seg::Name(n)] => float("cameras", n, c.f64(n).ok()),
                [Seg::Name("dof"), Seg::Name(n)] => {
                    let stored = c.props.0.get("dof").and_then(|d| d.get(n)).and_then(scene::Val::as_f64);
                    float("cameras", &format!("dof.{n}"), stored)
                }
                [Seg::Key(k)] => custom(&c.custom, Some(&c.custom_ranges), k, index),
                _ => unknown(),
            }
        }
        ("curves", None) => {
            let Ok(c) = scene.curve(&owner.name) else {
                return Prop::Missing(format!("no curve '{}'", owner.name));
            };
            match segs.as_slice() {
                [Seg::Name(n)] => float("curves", n, c.f64(n).ok()),
                [Seg::Key(k)] => custom(&c.custom, Some(&c.custom_ranges), k, index),
                [Seg::Name("splines"), Seg::Index(s), Seg::Name(kind), Seg::Index(p), Seg::Name(n)] => {
                    let Some(sp) = c.splines.get(*s) else { return Prop::Missing(format!("no spline {s}")) };
                    match *kind {
                        "points" => match sp.points.get(*p) {
                            Some(pt) => match *n {
                                "co" => match pt.co.get(index) {
                                    Some(&v) => float("spline_points", n, Some(v)),
                                    None => Prop::Missing(format!("'co' has no index {index}")),
                                },
                                _ => float("spline_points", n, None),
                            },
                            None => Prop::Missing(format!("spline {s} has no point {p}")),
                        },
                        "bezier_points" => match sp.bezier_points.get(*p) {
                            Some(bp) => {
                                let a = match *n {
                                    "co" => Some(bp.co),
                                    "handle_left" => Some(bp.handle_left),
                                    "handle_right" => Some(bp.handle_right),
                                    _ => None,
                                };
                                match a {
                                    Some(a) if index < 3 => float("bezier_points", n, Some(a[index])),
                                    Some(_) => Prop::Missing(format!("'{n}' has no index {index}")),
                                    None => float("bezier_points", n, None),
                                }
                            }
                            None => Prop::Missing(format!("spline {s} has no Bezier point {p}")),
                        },
                        _ => unknown(),
                    }
                }
                _ => unknown(),
            }
        }
        // A socket's value is written unclamped (a factor socket driven to 2 holds 2); its stored value is not in
        // the scene file (a driver always writes, so it is never read).
        ("scenes", None) if owner.name == scene.scene.name => match segs.as_slice() {
            [Seg::Key(k)] => custom(&scene.scene.custom, Some(&scene.scene.custom_ranges), k, index),
            _ => unknown(),
        },
        ("lights", None) => {
            let Ok(l) = scene.light(&owner.name) else {
                return Prop::Missing(format!("no light '{}'", owner.name));
            };
            match segs.as_slice() {
                [Seg::Name(n)] => {
                    let stored = l.f64s(n).ok().and_then(|a| a.get(index).copied()).or_else(|| l.f64(n).ok());
                    float("lights", n, stored)
                }
                [Seg::Key(k)] => custom(&l.custom, Some(&l.custom_ranges), k, index),
                _ => unknown(),
            }
        }
        // A material's own values are not in the scene file (only its animation): a slot nothing writes on a frame
        // would read 0.
        ("materials", None) => match segs.as_slice() {
            [Seg::Name(n)] => float("materials", n, None),
            _ => unknown(),
        },
        (_, Some("node_tree")) | ("node_groups", None) => match segs.as_slice() {
            [Seg::Name("nodes"), Seg::Key(_), Seg::Name("inputs" | "outputs"), Seg::Index(_), Seg::Name("default_value")] => {
                Prop::Known(Write::Float(-f64::INFINITY, f64::INFINITY), 0.0)
            }
            _ => unknown(),
        },
        _ => unknown(),
    }
}

fn object_property(scene: &Scene, o: &scene::Object, segs: &[Seg], index: usize) -> Option<Prop> {
    let ranges = custom_ranges_object(o);
    if let Some((w, stored, _)) = addon("objects", segs, &o.custom) {
        return Some(Prop::Known(w, stored));
    }
    Some(match segs {
        [Seg::Key(k)] => custom(&o.custom, ranges, k, index),
        [Seg::Name(n)] => {
            if let Some(p) = channel(
                "objects",
                n,
                index,
                &[
                    ("location", &o.location),
                    ("rotation_euler", &o.rotation_euler),
                    ("rotation_quaternion", &o.rotation_quaternion),
                    ("rotation_axis_angle", &o.rotation_axis_angle),
                    ("scale", &o.scale),
                    ("delta_location", &o.delta_location),
                    ("delta_rotation_euler", &o.delta_rotation_euler),
                    ("delta_rotation_quaternion", &o.delta_rotation_quaternion),
                    ("delta_scale", &o.delta_scale),
                ],
            ) {
                return Some(p);
            }
            if BOOLS.iter().any(|b| b.0 == "objects" && b.1 == *n) {
                let stored = match *n {
                    "hide_render" => o.hide_render,
                    "hide_viewport" => o.hide_viewport,
                    _ => o.bool(n).unwrap_or(false),
                };
                return Some(Prop::Known(Write::Bool, stored as u8 as f64));
            }
            if let Some((_, _, items)) = ENUMS.iter().find(|e| e.0 == "objects" && e.1 == *n) {
                let stored = o.str(n).ok().and_then(|s| items.iter().find(|i| i.0 == s)).map_or(0, |i| i.1);
                return Some(Prop::Known(Write::Enum, stored as f64));
            }
            if o.custom.0.contains_key(*n) {
                return Some(custom(&o.custom, ranges, n, index));
            }
            float("objects", n, o.f64(n).ok())
        }
        [Seg::Name("constraints"), Seg::Key(c), Seg::Name(n)] => match o.constraints.iter().find(|x| &x.name == c) {
            Some(con) => float("constraints", n, con.f64(n).ok()),
            None => Prop::Missing(format!("object '{}' has no constraint '{c}'", o.name)),
        },
        [Seg::Name("modifiers"), Seg::Key(m), Seg::Name(n)] => match o.modifiers.iter().find(|x| &x.name == m) {
            Some(md) => float("modifiers", n, md.f64(n).ok()),
            None => Prop::Missing(format!("object '{}' has no modifier '{m}'", o.name)),
        },
        [Seg::Name("pose"), Seg::Name("bones"), Seg::Key(b), rest @ ..] => {
            let Some(pb) = o.pose.as_ref().and_then(|p| p.bone(b)) else {
                return Some(Prop::Missing(format!("object '{}' has no pose bone '{b}'", o.name)));
            };
            match rest {
                // An add-on's property (`mmd_ik_toggle`) is stored as an ID property of its name.
                rest if addon("pose_bones", rest, &pb.custom).is_some() => {
                    let (w, stored, _) = addon("pose_bones", rest, &pb.custom).unwrap();
                    Prop::Known(w, stored)
                }
                // Another add-on's property, stored as an ID property of its name.
                [Seg::Name(n)] if pb.custom.0.contains_key(*n) => custom(&pb.custom, custom_ranges_bone(pb), n, index),
                [Seg::Name(n)] => channel(
                    "pose_bones",
                    n,
                    index,
                    &[
                        ("location", &pb.location),
                        ("rotation_euler", &pb.rotation_euler),
                        ("rotation_quaternion", &pb.rotation_quaternion),
                        ("rotation_axis_angle", &pb.rotation_axis_angle),
                        ("scale", &pb.scale),
                    ],
                )?,
                [Seg::Key(k)] => custom(&pb.custom, custom_ranges_bone(pb), k, index),
                [Seg::Name("constraints"), Seg::Key(c), Seg::Name(n)] => {
                    match pb.constraints.iter().find(|x| &x.name == c) {
                        Some(con) => float("constraints", n, con.f64(n).ok()),
                        None => Prop::Missing(format!("pose bone '{b}' has no constraint '{c}'")),
                    }
                }
                _ => return None,
            }
        }
        _ => {
            let _ = scene;
            return None;
        }
    })
}

fn custom_ranges_object(o: &scene::Object) -> Option<&HashMap<String, [f64; 2]>> {
    Some(&o.custom_ranges)
}

fn custom_ranges_bone(b: &scene::PoseBone) -> Option<&HashMap<String, [f64; 2]>> {
    Some(&b.custom_ranges)
}

/// A custom property's UI default (what the NLA starts its channel from), from the scene file's `custom_defaults`.
fn custom_default(scene: &Scene, owner: &Owner, path: &str, index: usize) -> Option<f64> {
    let segs = parse_path(path)?;
    let (defaults, key) = match (owner.collection.as_str(), segs.as_slice()) {
        ("objects", [Seg::Key(k)]) => (&scene.object(&owner.name).ok()?.custom_defaults, k),
        ("objects", [Seg::Name("pose"), Seg::Name("bones"), Seg::Key(b), Seg::Key(k)]) => {
            let pose = scene.object(&owner.name).ok()?.pose.as_ref()?;
            (&pose.bone(b)?.custom_defaults, k)
        }
        ("shape_keys", [Seg::Key(k)]) => (&scene.shape_keys_named(&owner.name).ok()?.custom_defaults, k),
        ("cameras", [Seg::Key(k)]) => (&scene.camera(&owner.name).ok()?.custom_defaults, k),
        ("curves", [Seg::Key(k)]) => (&scene.curve(&owner.name).ok()?.custom_defaults, k),
        ("scenes", [Seg::Key(k)]) if owner.name == scene.scene.name => (&scene.scene.custom_defaults, k),
        _ => return None,
    };
    let v = defaults.0.get(key.as_str())?;
    let v = match v {
        Val::List(a) => a.get(index)?,
        v => v,
    };
    match v {
        Val::Bool(b) => Some(*b as u8 as f64),
        v => v.as_f64(),
    }
}

/// A transform target: its object and bone.
fn target_ref(scene: &Scene, t: &scene::DriverTarget) -> Result<TargetRef> {
    let id = t.id.as_ref().ok_or_else(|| anyhow!("a transform target without an object"))?;
    ensure!(id.id_type == "OBJECT", "a transform target of type {}", id.id_type);
    let object = scene
        .objects
        .iter()
        .position(|o| o.name == id.name)
        .ok_or_else(|| anyhow!("no object '{}'", id.name))?;
    let bone = if t.bone_target.is_empty() {
        None
    } else {
        let pose = scene.objects[object].pose.as_ref().ok_or_else(|| anyhow!("'{}' has no pose", id.name))?;
        Some(
            pose.bones
                .iter()
                .position(|b| b.name == t.bone_target)
                .ok_or_else(|| anyhow!("'{}' has no bone '{}'", id.name, t.bone_target))?,
        )
    };
    Ok(TargetRef { object, bone, local: false })
}

// --- scripted expressions ---------------------------------------------------------------------------------------

/// A compiled scripted expression.
#[derive(Debug, Clone)]
enum Expr {
    Num(f64),
    Var(usize),
    Frame,
    Neg(Box<Expr>),
    Not(Box<Expr>),
    Bin(Bin, Box<Expr>, Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    If(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(Func, Vec<Expr>),
}

#[derive(Debug, Clone, Copy)]
enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Func {
    Abs,
    Min,
    Max,
    Clamp,
    Lerp,
    Smoothstep,
    Pow,
    Exp,
    Log,
    Sqrt,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Fmod,
    Radians,
    Degrees,
    Floor,
    Ceil,
    Trunc,
    Round,
    Int,
}

const FUNCS: &[(&str, Func, usize, usize)] = &[
    ("abs", Func::Abs, 1, 1),
    ("fabs", Func::Abs, 1, 1),
    ("min", Func::Min, 1, usize::MAX),
    ("max", Func::Max, 1, usize::MAX),
    ("clamp", Func::Clamp, 1, 3),
    ("lerp", Func::Lerp, 3, 3),
    ("smoothstep", Func::Smoothstep, 3, 3),
    ("pow", Func::Pow, 2, 2),
    ("exp", Func::Exp, 1, 1),
    ("log", Func::Log, 1, 2),
    ("sqrt", Func::Sqrt, 1, 1),
    ("sin", Func::Sin, 1, 1),
    ("cos", Func::Cos, 1, 1),
    ("tan", Func::Tan, 1, 1),
    ("asin", Func::Asin, 1, 1),
    ("acos", Func::Acos, 1, 1),
    ("atan", Func::Atan, 1, 1),
    ("atan2", Func::Atan2, 2, 2),
    ("fmod", Func::Fmod, 2, 2),
    ("radians", Func::Radians, 1, 1),
    ("degrees", Func::Degrees, 1, 1),
    ("floor", Func::Floor, 1, 1),
    ("ceil", Func::Ceil, 1, 1),
    ("trunc", Func::Trunc, 1, 1),
    ("round", Func::Round, 1, 1),
    ("int", Func::Int, 1, 1),
];

/// `Some(finite)`, else the domain error Blender flags.
#[inline]
fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

impl Expr {
    /// The value with the variables `xs` on `frame`; `None` on a division by zero or a domain error.
    fn eval(&self, xs: &[f64], frame: f64) -> Option<f64> {
        Some(match self {
            Expr::Num(v) => *v,
            Expr::Var(i) => xs[*i],
            Expr::Frame => frame,
            Expr::Neg(e) => -e.eval(xs, frame)?,
            Expr::Not(e) => (e.eval(xs, frame)? == 0.0) as u8 as f64,
            Expr::And(a, b) => {
                let x = a.eval(xs, frame)?;
                if x == 0.0 { x } else { b.eval(xs, frame)? }
            }
            Expr::Or(a, b) => {
                let x = a.eval(xs, frame)?;
                if x != 0.0 { x } else { b.eval(xs, frame)? }
            }
            Expr::If(c, a, b) => {
                if c.eval(xs, frame)? != 0.0 {
                    a.eval(xs, frame)?
                } else {
                    b.eval(xs, frame)?
                }
            }
            Expr::Bin(op, a, b) => {
                let (x, y) = (a.eval(xs, frame)?, b.eval(xs, frame)?);
                match op {
                    Bin::Add => x + y,
                    Bin::Sub => x - y,
                    Bin::Mul => x * y,
                    Bin::Div => {
                        if y == 0.0 {
                            return None;
                        }
                        x / y
                    }
                    Bin::Pow => finite(x.powf(y))?,
                    Bin::Eq => (x == y) as u8 as f64,
                    Bin::Ne => (x != y) as u8 as f64,
                    Bin::Lt => (x < y) as u8 as f64,
                    Bin::Le => (x <= y) as u8 as f64,
                    Bin::Gt => (x > y) as u8 as f64,
                    Bin::Ge => (x >= y) as u8 as f64,
                }
            }
            Expr::Call(f, args) => {
                let a = |i: usize| args[i].eval(xs, frame);
                let v = match f {
                    Func::Abs => a(0)?.abs(),
                    Func::Min | Func::Max => {
                        let mut m = a(0)?;
                        for k in 1..args.len() {
                            let x = a(k)?;
                            m = if *f == Func::Min { m.min(x) } else { m.max(x) };
                        }
                        m
                    }
                    Func::Clamp => {
                        let x = a(0)?;
                        if args.len() == 1 { x.max(0.0).min(1.0) } else { x.max(a(1)?).min(a(2)?) }
                    }
                    Func::Lerp => {
                        let (x, y, t) = (a(0)?, a(1)?, a(2)?);
                        x + (y - x) * t
                    }
                    Func::Smoothstep => {
                        let (e0, e1, x) = (a(0)?, a(1)?, a(2)?);
                        let d = e1 - e0;
                        if d == 0.0 {
                            return None;
                        }
                        let t = ((x - e0) / d).max(0.0).min(1.0);
                        t * t * (3.0 - 2.0 * t)
                    }
                    Func::Pow => a(0)?.powf(a(1)?),
                    Func::Exp => a(0)?.exp(),
                    Func::Log => {
                        let x = a(0)?;
                        if x <= 0.0 {
                            return None;
                        }
                        if args.len() == 2 { x.ln() / a(1)?.ln() } else { x.ln() }
                    }
                    Func::Sqrt => a(0)?.sqrt(),
                    Func::Sin => a(0)?.sin(),
                    Func::Cos => a(0)?.cos(),
                    Func::Tan => a(0)?.tan(),
                    Func::Asin => a(0)?.asin(),
                    Func::Acos => a(0)?.acos(),
                    Func::Atan => a(0)?.atan(),
                    Func::Atan2 => a(0)?.atan2(a(1)?),
                    Func::Fmod => a(0)? % a(1)?,
                    Func::Radians => a(0)?.to_radians(),
                    Func::Degrees => a(0)?.to_degrees(),
                    Func::Floor => a(0)?.floor(),
                    Func::Ceil => a(0)?.ceil(),
                    Func::Trunc | Func::Int => a(0)?.trunc(),
                    Func::Round => a(0)?.round(),
                };
                finite(v)?
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok<'s> {
    Num(f64),
    Name(&'s str),
    Op(&'static str),
}

const OPS: &[&str] = &["**", "==", "!=", "<=", ">=", "//", "<", ">", "+", "-", "*", "/", "%", "(", ")", ","];

fn tokens(s: &str) -> std::result::Result<Vec<Tok<'_>>, String> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    'outer: while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || (c == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit)) {
            let start = i;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'.') {
                i += 1;
            }
            if i < b.len() && matches!(b[i], b'e' | b'E') {
                i += 1;
                if i < b.len() && matches!(b[i], b'+' | b'-') {
                    i += 1;
                }
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let t = &s[start..i];
            out.push(Tok::Num(t.parse().map_err(|_| format!("number {t:?}"))?));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' || c >= 0x80 {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] >= 0x80) {
                i += 1;
            }
            out.push(Tok::Name(&s[start..i]));
            continue;
        }
        for op in OPS {
            if s[i..].starts_with(op) {
                out.push(Tok::Op(op));
                i += op.len();
                continue 'outer;
            }
        }
        return Err(format!("unexpected {:?}", &s[i..]));
    }
    Ok(out)
}

/// Compiles a scripted expression over the variables `names`; anything outside the grammar is an `Err` naming it.
fn compile(expression: &str, names: &[&str]) -> Result<Expr> {
    let fail = |why: String| anyhow!("driver expression {expression:?} not implemented: {why}");
    let toks = tokens(expression).map_err(fail)?;
    let mut p = Parser { t: &toks, i: 0, names };
    let e = p.ternary().map_err(fail)?;
    if p.i != toks.len() {
        return Err(fail(format!("unexpected {:?}", toks[p.i])));
    }
    Ok(e)
}

struct Parser<'t, 's> {
    t: &'t [Tok<'s>],
    i: usize,
    names: &'t [&'t str],
}

type Parsed = std::result::Result<Expr, String>;

impl<'t, 's> Parser<'t, 's> {
    fn peek(&self) -> Option<&'t Tok<'s>> {
        self.t.get(self.i)
    }

    fn eat_op(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn eat_word(&mut self, w: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Name(n)) if *n == w) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn ternary(&mut self) -> Parsed {
        let a = self.or()?;
        if self.eat_word("if") {
            let c = self.or()?;
            if !self.eat_word("else") {
                return Err("'if' without 'else'".into());
            }
            let b = self.ternary()?;
            return Ok(Expr::If(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(a)
    }

    fn or(&mut self) -> Parsed {
        let mut a = self.and()?;
        while self.eat_word("or") {
            a = Expr::Or(Box::new(a), Box::new(self.and()?));
        }
        Ok(a)
    }

    fn and(&mut self) -> Parsed {
        let mut a = self.not()?;
        while self.eat_word("and") {
            a = Expr::And(Box::new(a), Box::new(self.not()?));
        }
        Ok(a)
    }

    fn not(&mut self) -> Parsed {
        if self.eat_word("not") {
            return Ok(Expr::Not(Box::new(self.not()?)));
        }
        self.comparison()
    }

    fn comparison(&mut self) -> Parsed {
        let a = self.sum()?;
        const CMP: [(&str, Bin); 6] =
            [("==", Bin::Eq), ("!=", Bin::Ne), ("<=", Bin::Le), (">=", Bin::Ge), ("<", Bin::Lt), (">", Bin::Gt)];
        for (op, bin) in CMP {
            if self.eat_op(op) {
                let b = self.sum()?;
                if CMP.iter().any(|(o, _)| matches!(self.peek(), Some(Tok::Op(x)) if x == o)) {
                    return Err("a chained comparison".into());
                }
                return Ok(Expr::Bin(bin, Box::new(a), Box::new(b)));
            }
        }
        Ok(a)
    }

    fn sum(&mut self) -> Parsed {
        let mut a = self.product()?;
        loop {
            if self.eat_op("+") {
                a = Expr::Bin(Bin::Add, Box::new(a), Box::new(self.product()?));
            } else if self.eat_op("-") {
                a = Expr::Bin(Bin::Sub, Box::new(a), Box::new(self.product()?));
            } else {
                return Ok(a);
            }
        }
    }

    fn product(&mut self) -> Parsed {
        let mut a = self.unary()?;
        loop {
            if self.eat_op("*") {
                a = Expr::Bin(Bin::Mul, Box::new(a), Box::new(self.unary()?));
            } else if self.eat_op("/") {
                a = Expr::Bin(Bin::Div, Box::new(a), Box::new(self.unary()?));
            } else if matches!(self.peek(), Some(Tok::Op("//" | "%"))) {
                return Err(format!("operator {:?}", self.peek().unwrap()));
            } else {
                return Ok(a);
            }
        }
    }

    fn unary(&mut self) -> Parsed {
        if self.eat_op("-") {
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        if self.eat_op("+") {
            return self.unary();
        }
        self.power()
    }

    fn power(&mut self) -> Parsed {
        let a = self.atom()?;
        if self.eat_op("**") {
            return Ok(Expr::Bin(Bin::Pow, Box::new(a), Box::new(self.unary()?)));
        }
        Ok(a)
    }

    fn atom(&mut self) -> Parsed {
        let Some(t) = self.peek().cloned() else { return Err("unexpected end".into()) };
        self.i += 1;
        match t {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::Op("(") => {
                let e = self.ternary()?;
                if !self.eat_op(")") {
                    return Err("missing ')'".into());
                }
                Ok(e)
            }
            Tok::Name(name) => {
                if matches!(self.peek(), Some(Tok::Op("("))) {
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.eat_op(")") {
                        loop {
                            args.push(self.ternary()?);
                            if self.eat_op(")") {
                                break;
                            }
                            if !self.eat_op(",") {
                                return Err(format!("arguments of {name}"));
                            }
                        }
                    }
                    let Some(&(_, f, lo, hi)) = FUNCS.iter().find(|x| x.0 == name) else {
                        return Err(format!("function {name}"));
                    };
                    if args.len() < lo || args.len() > hi || (f == Func::Clamp && args.len() == 2) {
                        return Err(format!("function {name} with {} arguments", args.len()));
                    }
                    return Ok(Expr::Call(f, args));
                }
                if let Some(k) = self.names.iter().position(|n| *n == name) {
                    return Ok(Expr::Var(k));
                }
                match name {
                    "pi" => Ok(Expr::Num(std::f64::consts::PI)),
                    "True" => Ok(Expr::Num(1.0)),
                    "False" => Ok(Expr::Num(0.0)),
                    "frame" => Ok(Expr::Frame),
                    _ => Err(format!("name {name:?}")),
                }
            }
            Tok::Op(o) => Err(format!("unexpected {o:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(e: &str) -> Option<f64> {
        compile(e, &["a", "b"]).unwrap().eval(&[2.0, -3.0], 7.5)
    }

    #[test]
    fn expressions() {
        assert_eq!(v("-a * (b + 1) / 4 - -1"), Some(2.0));
        assert_eq!(v("-a ** 2"), Some(-4.0));
        assert_eq!(v("a if b > 0 else frame"), Some(7.5));
        assert_eq!(v("not a > 0 or b < 0 and 5"), Some(5.0));
        assert_eq!(v("a / (b + 3)"), None);
        assert_eq!(v("round(-2.5) + int(-2.7) + fmod(-7, 3)"), Some(-3.0 - 2.0 - 1.0));
        for bad in ["a.x", "a b", "var", "a < b < 1", "a // 2", "clamp(a, b)", "sin()"] {
            assert!(compile(bad, &["a", "b"]).is_err(), "{bad}");
        }
    }

    #[test]
    fn paths() {
        assert_eq!(
            parse_path(r#"pose.bones["a \"b\" ü"].constraints["c"].influence"#).unwrap(),
            vec![
                Seg::Name("pose"),
                Seg::Name("bones"),
                Seg::Key("a \"b\" ü".into()),
                Seg::Name("constraints"),
                Seg::Key("c".into()),
                Seg::Name("influence")
            ]
        );
        assert_eq!(parse_path("splines[0].points[12].co").unwrap()[3], Seg::Index(12));
        assert_eq!(split_index("location[2]"), ("location", 2));
        assert_eq!(split_index(r#"["x"]"#), (r#"["x"]"#, 0));
    }

    /// The fast Bezier segment gives the `fcurve` module's value wherever it answers.
    #[test]
    fn bezier_segment_is_fcurves() {
        let mut x: u64 = 7;
        let mut r = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut answered, mut loose) = (0, 0);
        for _ in 0..2000 {
            let (fa, fb) = (r() * 10.0, 10.0 + r() * 20.0);
            let (va, vb) = (r() * 4.0 - 2.0, r() * 4.0 - 2.0);
            let ar = [fa + r() * 25.0, va + r() * 6.0 - 3.0];
            let bl = [fb - r() * 25.0, vb + r() * 6.0 - 3.0];
            let key = |frame, value, left, right| fcurve::Key { frame, value, left, right, interpolation: Interpolation::Bezier };
            let curve = fcurve::Curve::new(
                vec![key(fa, va, [fa - 1.0, va], ar), key(fb, vb, bl, [fb + 1.0, vb])],
                Extrapolation::Constant,
                ValueKind::default(),
                &[],
            )
            .unwrap();
            for k in 1..20 {
                let frame = (fa + (fb - fa) * k as f64 / 20.0) as f32 as f64;
                if let Some(v) = bezier_segment([fa, va], ar, bl, [fb, vb], frame) {
                    answered += 1;
                    let w = curve.eval(frame);
                    // The same t to ~1e-9 before both round it to 32 bits: at most an ulp of the value apart.
                    assert!((v - w).abs() <= 1e-6 * w.abs().max(1.0), "{v} {w} at {frame} of {fa} {va} {ar:?} {bl:?} {fb} {vb}");
                    if (v - w).abs() > 1e-9 {
                        loose += 1;
                    }
                }
            }
        }
        assert!(answered > 10000, "{answered} answered, {loose} beyond 1e-9");
    }

    #[test]
    fn locate_gallops() {
        let fr: Vec<f32> = (0..100).map(|i| (i * i) as f32).collect();
        for f in [0.5, 1.0, 50.0, 2500.5, 9800.0] {
            for start in [0u32, 7, 98] {
                let mut c = start;
                let i = locate(&fr, fr[0], fr[99], f, &mut c);
                assert!(fr[i] as f64 <= f && f < fr[i + 1] as f64, "{f} {start} {i}");
            }
        }
    }
}


