//! Blender's NLA: an animation data's tracks of strips, each strip playing an action, blended bottom to top, with
//! the animation data's own action on top.
//!
//! What Blender 4.2 does, as its numbers show it (`tests/blender/nla_cases.py`):
//!
//! - Whether the NLA runs at all: it does when `use_nla` is on and the tracks it evaluates hold at least one strip
//!   (muted strips count). The tracks it evaluates are the solo ones when any track is solo (a solo track plays even
//!   when muted, and the animation data's action then does not play), else the unmuted ones. Otherwise (no tracks,
//!   only empty or muted ones, `use_nla` off) the action alone is evaluated as it is: every F-curve at the scene
//!   frame with its own extrapolation, `action_blend_type`, `action_influence` and `action_extrapolation` ignored,
//!   and only the channels it keys are written.
//! - Which channels the NLA writes (the rest keep their stored values): every channel keyed by the action (even
//!   under solo, where it does not play) or by a strip of an evaluated track (muted strips too). A channel written
//!   but given nothing on a frame takes its property's default ([`default_of`]: location, Euler angles, axis-angle
//!   0, quaternion (1, 0, 0, 0), scale 1, a shape key's value 0, a constraint's influence 0 (not 1); a custom property its
//!   UI default, 0 without UI data), not its stored value. A quaternion is one channel of four: when any component is written all four are,
//!   the others from the default.
//! - Which strip of a track plays (one a track): the first strip whose frames hold the frame (ends included; of two
//!   touching strips the earlier); before the first strip, the first strip held at its start when its
//!   extrapolation is HOLD; past a strip's end and before the next strip's start (or past the last), that strip held
//!   at its end when its extrapolation is HOLD or HOLD_FORWARD (a later strip's HOLD never reaches back). A muted
//!   strip is found as any other and then plays nothing: it does not let an earlier strip hold through it.
//! - A strip's time: held strips are evaluated at their start or end (the clamped frame `c`), controls included.
//!   Without animated time, the action frame is `action_start + fmod(c - start, L * scale) / scale` (`L` =
//!   `action_end - action_start`), reversed `action_end - ..`; at the strip's end with a whole repeat count, the
//!   action's end (reversed: its start). With animated time, the `strip_time` curve's value at `c` is the action frame
//!   as it is (scale, repeat and reverse ignored); cyclic, `fmod(t - action_start, L)` (C's `fmod`, sign of the
//!   dividend), which Blender does NOT shift back by `action_start`.
//! - A strip's influence: animated, the `influence` curve at `c` clamped to [0, 1] (the blends ignored; a strip
//!   without animated influence stores 0 and it means nothing); else `(c - start) / blend_in` within `blend_in` of
//!   the start, `(end - c) / blend_out` within `blend_out` of the end, 1 otherwise: a strip held before its start
//!   with a blend in, or after its end with a blend out, plays at influence 0. `use_auto_blend` changes nothing at
//!   evaluation: the stored `blend_in`/`blend_out` (which Blender recomputes when strips are edited) are used.
//! - The action above the tracks (when the NLA runs and no track is solo): evaluated at the scene frame itself (never
//!   held at its range's ends) with `action_blend_type` and `action_influence`; HOLD plays it on every frame,
//!   HOLD_FORWARD from the start of its range, NOTHING within its range. Its range is its keys' ([`action_range`]):
//!   the manual frame range and the keys' handles do not count.
//! - The blend of a value `v` at influence `i` over the stack below (`lower`, the default at the bottom), component
//!   by component: REPLACE `lower + (v - lower) i`, ADD `lower + v i`, SUBTRACT `lower - v i`, MULTIPLY
//!   `lower (1 - i + v i)`; COMBINE by the property's kind ([`Mix`]): `lower + (v - default) i`, a scale
//!   `lower (v / default)^i` (NaN where the ratio is negative, as Blender's), a quaternion
//!   `normalize(lower) * normalize(v)^i` (`v^i` turning by `i` times `v`'s angle, the long way when `v`'s w < 0).
//!   A strip whose action lacks a channel leaves it as it is below; a quaternion the action keys only some
//!   components of takes the others from the default (1, 0, 0, 0), under every blend.
//!
//! Where ours differs: none measurable. The frame is taken as Blender's scene time, a 32-bit float, and the time
//! mapping is done in 32-bit floats as Blender's (a frame at a cycle's end falls on the side Blender's rounding puts
//! it: `fmod` of two 32-bit values, then the division); so is a quaternion's COMBINE ([`blend_quaternion`]: Blender's
//! 32-bit angle drops rotations under about 5e-4 rad); the other blends are in 64-bit. The largest difference over the
//! cases is 1.6e-6 (`tests/nla.rs`).
//! Not implemented (an `Err` naming it): transition, meta and sound strips, strip F-curve modifiers, tweak mode, a
//! strip of an empty action range or a scale or repeat not above 0, overlapping strips on a track.

use anyhow::{bail, ensure, Result};

/// How a strip (or the animation data's action) mixes its values into the stack below it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Replace,
    Add,
    Subtract,
    Multiply,
    Combine,
}

impl Blend {
    /// From Blender's name (`NlaStrip.blend_type`, `AnimData.action_blend_type`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "REPLACE" => Self::Replace,
            "ADD" => Self::Add,
            "SUBTRACT" => Self::Subtract,
            "MULTIPLY" => Self::Multiply,
            "COMBINE" => Self::Combine,
            _ => bail!("nla: unknown blend type {name:?}"),
        })
    }
}

/// What a strip does outside its frames (`NlaStrip.extrapolation`, `AnimData.action_extrapolation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrapolation {
    Hold,
    HoldForward,
    Nothing,
}

impl Extrapolation {
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "HOLD" => Self::Hold,
            "HOLD_FORWARD" => Self::HoldForward,
            "NOTHING" => Self::Nothing,
            _ => bail!("nla: unknown extrapolation {name:?}"),
        })
    }
}

/// How COMBINE mixes a property: by its kind, which its RNA path names ([`Mix::of_path`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mix {
    /// Location, Euler and axis-angle rotations, shape key values, custom properties: the difference from the
    /// default is added.
    Add,
    /// Scale: the ratio to the default (1 when the default is 0) is multiplied in.
    Scale,
    /// A quaternion's four components together ([`Plan::quaternion`]).
    Quaternion,
}

impl Mix {
    /// The kind of the property at `path` (an F-curve's RNA path).
    pub fn of_path(path: &str) -> Self {
        match last_name(path) {
            "rotation_quaternion" | "delta_rotation_quaternion" => Self::Quaternion,
            "scale" | "delta_scale" => Self::Scale,
            _ => Self::Add,
        }
    }
}

/// The property name a path ends in (`location` of `pose.bones["b"].location`); empty for a custom property.
fn last_name(path: &str) -> &str {
    if path.ends_with("\"]") {
        return "";
    }
    path.rsplit('.').next().unwrap_or(path)
}

/// The default the NLA starts a channel from, by its path: `None` for a property this does not know (a custom
/// property's is its UI default, 0 without UI data, which the scene file does not hold).
pub fn default_of(path: &str, index: usize) -> Option<f64> {
    match last_name(path) {
        "location" | "delta_location" | "rotation_euler" | "delta_rotation_euler" | "rotation_axis_angle" => Some(0.0),
        "rotation_quaternion" | "delta_rotation_quaternion" => Some(if index == 0 { 1.0 } else { 0.0 }),
        "scale" | "delta_scale" => Some(1.0),
        "value" if path.starts_with("key_blocks[") => Some(0.0),
        // Not the 1 a new constraint has: the NLA's default for it is 0.
        "influence" if path.contains("constraints[") => Some(0.0),
        _ => None,
    }
}

/// An action's range as the NLA takes it for the animation data's action: from its curves' first key to their last
/// (`(first, last)` a curve), one frame long when those are one frame; `None` without keys.
pub fn action_range(curves: impl IntoIterator<Item = (f64, f64)>) -> Option<[f64; 2]> {
    let (lo, hi) = curves.into_iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), (a, b)| (l.min(a), h.max(b)));
    if lo > hi {
        return None;
    }
    Some(if lo == hi { [lo, lo + 1.0] } else { [lo, hi] })
}

/// A strip of a track: an action clip.
#[derive(Clone, Debug, PartialEq)]
pub struct Strip {
    pub frame_start: f64,
    pub frame_end: f64,
    pub action_start: f64,
    pub action_end: f64,
    pub scale: f64,
    pub repeat: f64,
    pub blend: Blend,
    pub extrapolation: Extrapolation,
    pub blend_in: f64,
    pub blend_out: f64,
    /// The influence is the strip's own `influence` curve (the caller evaluates it), not the blends.
    pub animated_influence: bool,
    /// The action frame is the strip's own `strip_time` curve (the caller evaluates it).
    pub animated_time: bool,
    pub animated_time_cyclic: bool,
    pub reverse: bool,
    pub mute: bool,
}

impl Strip {
    /// Whether a strip of Blender's `type` with these F-curve modifiers (`FModifier.type`) can be evaluated: a
    /// clip without modifiers; a transition, meta or sound strip, or any modifier, is an `Err` naming it.
    pub fn check(kind: &str, modifiers: &[&str]) -> Result<()> {
        match kind {
            "CLIP" => {}
            "TRANSITION" | "META" | "SOUND" => bail!("nla: {kind} strips are not implemented"),
            _ => bail!("nla: unknown strip type {kind:?}"),
        }
        if !modifiers.is_empty() {
            bail!("nla: strip F-curve modifiers are not implemented ({})", modifiers.join(", "));
        }
        Ok(())
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.action_end > self.action_start, "nla: strip of an empty action range");
        ensure!(self.scale > 0.0 && self.repeat > 0.0, "nla: strip of scale {} repeat {}", self.scale, self.repeat);
        Ok(())
    }

    /// The frame a strip is evaluated at on `frame` (its controls too): `frame` held within its ends.
    pub fn control_frame(&self, frame: f64) -> f64 {
        frame.clamp(self.frame_start, self.frame_end)
    }

    /// Whether the strip plays on `frame` by its own extrapolation (alone on its track: [`Track::strip_at`] says
    /// which strip of a track plays).
    pub fn plays(&self, frame: f64) -> bool {
        if frame < self.frame_start {
            self.extrapolation == Extrapolation::Hold
        } else if frame > self.frame_end {
            self.extrapolation != Extrapolation::Nothing
        } else {
            true
        }
    }

    /// The action frame at control frame `c` (`time`: the `strip_time` curve's value there, when animated), in
    /// 32-bit floats as Blender (which side of a cycle's end a frame falls on is decided by its rounding).
    fn action_frame(&self, c: f64, time: Option<f64>) -> f64 {
        let (start, end) = (self.action_start as f32, self.action_end as f32);
        let length = end - start;
        if self.animated_time {
            let t = time.unwrap_or(self.action_start) as f32;
            return if self.animated_time_cyclic { ((t - start) % length) as f64 } else { t as f64 };
        }
        let c = c as f32;
        if c == self.frame_end as f32 && self.repeat == self.repeat.floor() {
            return if self.reverse { start as f64 } else { end as f64 };
        }
        let scale = self.scale as f32;
        let t = ((c - self.frame_start as f32) % (length * scale)) / scale;
        (if self.reverse { end - t } else { start + t }) as f64
    }

    /// The influence from the blends at control frame `c`.
    fn blend_influence(&self, c: f64) -> f64 {
        if self.blend_in > 0.0 && c <= self.frame_start + self.blend_in {
            (c - self.frame_start) / self.blend_in
        } else if self.blend_out > 0.0 && c >= self.frame_end - self.blend_out {
            (self.frame_end - c) / self.blend_out
        } else {
            1.0
        }
    }

    /// The strip on `frame` (which plays: the caller has decided) with its controls' values at
    /// [`Strip::control_frame`].
    pub fn sample(&self, frame: f64, controls: Controls) -> StripSample {
        let c = self.control_frame(scene_time(frame));
        let influence = if self.animated_influence {
            controls.influence.unwrap_or(0.0).clamp(0.0, 1.0)
        } else {
            self.blend_influence(c)
        };
        StripSample { action_frame: self.action_frame(c, controls.time), influence }
    }
}

/// Where a strip plays on a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StripSample {
    /// The frame of the strip's action to evaluate.
    pub action_frame: f64,
    /// Its weight in the blend (from the blends; a strip with animated influence: replace it by the `influence`
    /// curve's value at [`Strip::control_frame`] clamped to [0, 1], or use [`Strip::sample`]).
    pub influence: f64,
}

/// Which action frame a strip plays on `frame` and its influence (from its blends), `None` where it does not play by
/// its own extrapolation ([`Strip::plays`]). `animated_time` is the strip's `strip_time` curve's value at
/// [`Strip::control_frame`] when `strip.animated_time`.
pub fn strip_time(strip: &Strip, frame: f64, animated_time: Option<f64>) -> Option<StripSample> {
    let frame = scene_time(frame);
    if !strip.plays(frame) {
        return None;
    }
    let c = strip.control_frame(frame);
    Some(StripSample { action_frame: strip.action_frame(c, animated_time), influence: strip.blend_influence(c) })
}

/// A frame as Blender's scene time: a 32-bit float.
fn scene_time(frame: f64) -> f64 {
    frame as f32 as f64
}

/// A track, its strips in frame order.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub strips: Vec<Strip>,
    pub mute: bool,
    pub solo: bool,
}

impl Track {
    /// The strip that plays on `frame`, `None` when none does (a muted strip found plays nothing).
    pub fn strip_at(&self, frame: f64) -> Option<usize> {
        let first = self.strips.first()?;
        let found = if frame < first.frame_start {
            (first.extrapolation == Extrapolation::Hold).then_some(0)
        } else {
            // The last strip starting at or before the frame: inside it, or past its end (before the next).
            let i = self.strips.partition_point(|s| s.frame_start <= frame) - 1;
            // Of two touching strips the earlier holds the shared frame.
            let i = if i > 0 && frame <= self.strips[i - 1].frame_end { i - 1 } else { i };
            let s = &self.strips[i];
            (frame <= s.frame_end || s.extrapolation != Extrapolation::Nothing).then_some(i)
        };
        found.filter(|&i| !self.strips[i].mute)
    }
}

/// The animation data's own action above the tracks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionLayer {
    pub blend: Blend,
    pub influence: f64,
    pub extrapolation: Extrapolation,
    /// The action's key range ([`action_range`]).
    pub range: [f64; 2],
}

impl ActionLayer {
    fn plays(&self, frame: f64) -> bool {
        match self.extrapolation {
            Extrapolation::Hold => true,
            Extrapolation::HoldForward => frame >= self.range[0],
            Extrapolation::Nothing => self.range[0] <= frame && frame <= self.range[1],
        }
    }
}

/// An animation data's whole stack.
#[derive(Clone, Debug, PartialEq)]
pub struct Stack {
    tracks: Vec<Track>,
    action: Option<ActionLayer>,
    /// The tracks evaluated (solo ones when any is solo, else the unmuted), bottom to top.
    evaluated: Vec<usize>,
    solo: bool,
    nla: bool,
}

/// What the strip's own curves give on a frame (the caller evaluates them).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Controls {
    /// The `strip_time` curve's value (when the strip's time is animated).
    pub time: Option<f64>,
    /// The `influence` curve's value (when the strip's influence is animated).
    pub influence: Option<f64>,
}

/// One action playing on a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    /// Index into the stack's tracks; `tracks.len()` for the animation data's action.
    pub track: usize,
    /// Index into the track's strips (0 for the action).
    pub strip: usize,
    pub action_frame: f64,
    pub influence: f64,
    pub blend: Blend,
}

/// The actions playing on a frame, bottom to top: made once a frame by [`Stack::plan`], then asked channel by
/// channel. Reused from frame to frame (no allocation once grown).
#[derive(Clone, Debug, Default)]
pub struct Plan {
    layers: Vec<Layer>,
    /// The action alone, evaluated as it is (the NLA does not run).
    direct: bool,
}

impl Stack {
    /// A stack Blender's way: `tweak_mode` on, or a strip of an empty action range or a scale or repeat not above 0,
    /// is an `Err` (check each strip's type and modifiers with [`Strip::check`]).
    pub fn new(tracks: Vec<Track>, action: Option<ActionLayer>, use_nla: bool, tweak_mode: bool) -> Result<Self> {
        if tweak_mode {
            bail!("nla: animation data in tweak mode is not implemented");
        }
        for (t, track) in tracks.iter().enumerate() {
            for (i, s) in track.strips.iter().enumerate() {
                s.validate()?;
                if let Some(n) = track.strips.get(i + 1) {
                    ensure!(s.frame_end <= n.frame_start, "nla: track {t}'s strips {i} and {} overlap", i + 1);
                }
            }
        }
        let solo = tracks.iter().any(|t| t.solo);
        let evaluated: Vec<usize> = (0..tracks.len()).filter(|&t| if solo { tracks[t].solo } else { !tracks[t].mute }).collect();
        let nla = use_nla && evaluated.iter().any(|&t| !tracks[t].strips.is_empty());
        Ok(Self { tracks, action, evaluated, solo, nla })
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub fn action(&self) -> Option<&ActionLayer> {
        self.action.as_ref()
    }

    /// Whether the NLA runs (else the action alone is evaluated as it is).
    pub fn nla(&self) -> bool {
        self.nla
    }

    /// Whether the stack writes a channel: `action_keys` whether the animation data's action keys it,
    /// `strip_keys(track, strip)` whether a strip's action does. For a quaternion ask for each component: when any
    /// is written and [`Stack::nla`], all four are.
    pub fn writes(&self, action_keys: bool, mut strip_keys: impl FnMut(usize, usize) -> bool) -> bool {
        let action_keys = action_keys && self.action.is_some();
        if !self.nla {
            return action_keys;
        }
        action_keys
            || self.evaluated.iter().any(|&t| (0..self.tracks[t].strips.len()).any(|s| strip_keys(t, s)))
    }

    /// The layers playing on `frame` into `plan`. `controls(track, strip, c)` gives a strip's own curves' values at
    /// frame `c` (its [`Strip::control_frame`]); it is called only for strips with an animated time or influence.
    pub fn plan(&self, frame: f64, mut controls: impl FnMut(usize, usize, f64) -> Controls, plan: &mut Plan) {
        let frame = scene_time(frame);
        plan.layers.clear();
        plan.direct = !self.nla;
        let top = Layer { track: self.tracks.len(), strip: 0, action_frame: frame, influence: 1.0, blend: Blend::Replace };
        if !self.nla {
            if self.action.is_some() {
                plan.layers.push(top);
            }
            return;
        }
        for &t in &self.evaluated {
            let track = &self.tracks[t];
            let Some(i) = track.strip_at(frame) else { continue };
            let s = &track.strips[i];
            let c = if s.animated_time || s.animated_influence { controls(t, i, s.control_frame(frame)) } else { Controls::default() };
            let sample = s.sample(frame, c);
            plan.layers.push(Layer {
                track: t,
                strip: i,
                action_frame: sample.action_frame,
                influence: sample.influence,
                blend: s.blend,
            });
        }
        if let (false, Some(a)) = (self.solo, &self.action) {
            if a.plays(frame) {
                plan.layers.push(Layer { influence: a.influence, blend: a.blend, ..top });
            }
        }
    }
}

impl Plan {
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Whether the action alone is evaluated as it is: then [`Plan::value`] is the action's value, and is to be asked
    /// only for channels the action keys.
    pub fn direct(&self) -> bool {
        self.direct
    }

    /// A scalar channel's value: `value(layer)` is the layer's action's value of the channel at
    /// `layer.action_frame` (`None` when that action does not key it); `default` is the property's default.
    pub fn value(&self, default: f64, mix: Mix, mut value: impl FnMut(&Layer) -> Option<f64>) -> f64 {
        if self.direct {
            return self.layers.first().and_then(&mut value).unwrap_or(default);
        }
        let mut lower = default;
        for l in &self.layers {
            if let Some(v) = value(l) {
                lower = if l.blend == Blend::Combine {
                    blend_combine(lower, v, default, mix, l.influence)
                } else {
                    blend(lower, v, l.blend, l.influence)
                };
            }
        }
        lower
    }

    /// A quaternion channel (`w, x, y, z`), its four components together: `value(layer)` gives the components the
    /// layer's action keys.
    pub fn quaternion(&self, mut value: impl FnMut(&Layer) -> [Option<f64>; 4]) -> [f64; 4] {
        const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];
        if self.direct {
            let v = self.layers.first().map(&mut value).unwrap_or([None; 4]);
            return std::array::from_fn(|k| v[k].unwrap_or(IDENTITY[k]));
        }
        let mut lower = IDENTITY;
        for l in &self.layers {
            let v = value(l);
            if v.iter().all(Option::is_none) {
                continue;
            }
            let v: [f64; 4] = std::array::from_fn(|k| v[k].unwrap_or(IDENTITY[k]));
            lower = if l.blend == Blend::Combine {
                blend_quaternion(lower, v, l.influence)
            } else {
                std::array::from_fn(|k| blend(lower[k], v[k], l.blend, l.influence))
            };
        }
        lower
    }
}

/// One component's blend: `value` with weight `influence` over `lower`. COMBINE here is that of a property whose
/// default is 0 and that adds ([`blend_combine`] for the others).
pub fn blend(lower: f64, value: f64, mode: Blend, influence: f64) -> f64 {
    match mode {
        Blend::Replace => lower + (value - lower) * influence,
        Blend::Add | Blend::Combine => lower + value * influence,
        Blend::Subtract => lower - value * influence,
        Blend::Multiply => lower * (1.0 - influence + value * influence),
    }
}

/// COMBINE of a scalar property of kind `mix` and default `default` (a quaternion: [`blend_quaternion`]).
pub fn blend_combine(lower: f64, value: f64, default: f64, mix: Mix, influence: f64) -> f64 {
    match mix {
        Mix::Scale => {
            let base = if default == 0.0 { 1.0 } else { default };
            lower * (value / base).powf(influence)
        }
        Mix::Add | Mix::Quaternion => lower + (value - default) * influence,
    }
}

/// COMBINE of a quaternion (`w, x, y, z`): `normalize(lower) * normalize(value)^influence`, in 32-bit floats as
/// Blender's: each quaternion scaled by the reciprocal of its length, `value^influence` rebuilt as
/// `(cos a, axis sin a)` with `a = influence acos(w)` and the axis `value`'s xyz scaled to length `sin a`. The 32-bit
/// `w` makes this coarse at small angles: a rotation under about 5e-4 rad has `w` = 1 and is dropped, and one of
/// 3e-3 rad comes out about 6% short. The long way round when `w` < 0.
pub fn blend_quaternion(lower: [f64; 4], value: [f64; 4], influence: f64) -> [f64; 4] {
    let a = normalized32(lower.map(|x| x as f32));
    let v = normalized32(value.map(|x| x as f32));
    let angle = influence as f32 * v[0].clamp(-1.0, 1.0).acos();
    let (si, co) = angle.sin_cos();
    let d = v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
    let s = if d > 1e-35 { si / d.sqrt() } else { 0.0 };
    let b = [co, v[1] * s, v[2] * s, v[3] * s];
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
    .map(f64::from)
}

/// A quaternion scaled to unit length by its length's reciprocal, in 32-bit floats; the zero one is the identity.
fn normalized32(q: [f32; 4]) -> [f32; 4] {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if n > 0.0 {
        let r = 1.0 / n;
        q.map(|x| x * r)
    } else {
        [1.0, 0.0, 0.0, 0.0]
    }
}
