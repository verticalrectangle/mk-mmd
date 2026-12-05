//! Bezier handles: what Blender's `FCurve.update()` leaves in `keyframe_points[i].handle_left` / `handle_right`, and
//! what it does to the keys themselves (`normalise_keys`).
//!
//! What Blender 4.2 does, as its numbers show it (`tests/blender/handles_cases.py`; found from recorded numbers only):
//!
//! **The keys** (`normalise_keys`). `update()` sorts the keys by frame (stable: of keys on one frame the one written later
//! stays later) and merges a key into the key kept before it when its frame is less than 0.01 after that key's frame:
//! the later key replaces the kept one (value, handle types, interpolation, stored handles) and is moved to the kept
//! key's frame, unless the later key's own frame is a whole number, which is then kept; its stored handles move with
//! it. The next key is compared with the merged key's frame, so a run of keys 0.004 apart collapses into keys 0.01 or
//! more apart. Keys at 2.0, 2.004, 2.008 become one key at 2.0 with the value written at 2.008; 1.995, 2.0 one key at
//! 2.0; 2.495, 2.5 one at 2.495. (`keyframe_points.insert` replaces a key within 0.01 itself, keeping the existing
//! key's frame: that is the insert's, not `update`'s.) Handle types and interpolations are not changed.
//!
//! **Stored handles** (FREE and ALIGNED keep theirs). First, on every key: when the left handle is right of the key and
//! the right handle left of it, the two are swapped; otherwise a handle on the wrong side is moved onto the key's
//! frame (its value kept). A single key keeps its handles so corrected and nothing else.
//!
//! **Without smoothing** (`auto_smoothing` NONE), each key from its neighbours alone. With `a`, `b` the frame gaps to
//! the previous and next key and `c = 1 / 2.5614`:
//! - AUTO and AUTO_CLAMPED: the handles lie on one line through the key whose slope is the mean of the two segments'
//!   slopes; the left handle is `c·min(a, 5b)` frames before the key, the right `c·min(b, 5a)` after it. The first and
//!   last key: the slope of their one segment, both handles `c·gap` from the key; flat instead when the extrapolation
//!   is CONSTANT and both handles are automatic.
//! - AUTO_CLAMPED sides: at a key not strictly between its neighbours' values (a local extreme, or a neighbour of the
//!   same value) they are flat; else, where such a handle passes its neighbour's value, the slope is cut to reach it
//!   exactly and every handle of the key (FREE and ALIGNED ones too) is turned onto that slope, keeping its frame.
//!   An AUTO side at the same key keeps the unclamped slope at an extreme.
//! - VECTOR: a third of the way to the neighbouring key; at the first and last key the mirror of the other side's.
//! - ALIGNED: turned to point opposite the key's other handle, keeping its length (a handle of length 0 gets length 1);
//!   both ALIGNED: the right one turns to the left; ALIGNED beside FREE is left as it is.
//! - A curve whose first modifier is a Cycles modifier repeating both ways without limits (`Ends::cyclic`) treats its
//!   first and last keys as neighbours across the cycle (the key before the first is the second-to-last moved back by
//!   the last key's offset from the first), when all four handles of those two keys are automatic; else as CONSTANT or
//!   LINEAR. There, when either end key has an AUTO_CLAMPED handle and the ends are an extreme across the cycle, all
//!   four handles of the two end keys are flat.
//! - A key's interpolation (and its neighbours') changes nothing.
//!
//! **Continuous acceleration** (`auto_smoothing` CONT_ACCEL, what every curve `mk build` makes has: Blender's
//! preference `edit.fcurve_new_auto_smoothing`, CONT_ACCEL in both the user's preferences mk starts Blender with and
//! the factory settings). Every handle is a third of its segment from its key, and the slopes of all keys are solved
//! together: the curve's second derivative (by frame) is continuous across every key; at a first or last key with
//! CONSTANT extrapolation the slope is 0, with LINEAR the second derivative there is 0; a cyclic curve's first and last
//! keys are one key of a periodic system. With AUTO_CLAMPED each key's slope is held to the interval its two neighbours'
//! values allow (a handle never passes its neighbour's value; 0 at an extreme), and among the slopes so held Blender's
//! are the ones minimising the curve's bending energy (∫ f''² over the curve): a box-constrained convex problem whose
//! solution we find exactly (block principal pivoting on the tridiagonal system). Blender writes the handles' frames in
//! 32-bit floats before it solves, and the second derivative beside a key held flat is taken with that key's handles
//! at their stored (rounded) frames; we do the same, which matters where a frame's 32-bit step is a sizeable part of a
//! gap (gaps of 0.011 at frame 12,000). At a cyclic curve's ends held flat the handles are a third of the gap across the
//! cycle; else a third of the first (last) segment on both sides.
//!
//! Outputs are rounded to 32-bit floats as Blender stores them, and the frames of automatic and VECTOR handles are
//! computed in Blender's 32-bit order of operations, which shows in the last bit: an inner handle `x ± gap/k` (`k` 3
//! with smoothing, `2.5614` without, the gap `min(gap, 5·other)` there), a VECTOR one `x + (neighbour − x)·(1/3)`; an end
//! key's outer handle from the key mirrored through it, `p = 2x − neighbour`, as `x + (p − x)/k` (VECTOR:
//! `·(1/3)`), except with smoothing at a LINEAR curve's ends of three keys or more and at a cyclic curve's ends not held
//! flat, where it is the inner handle mirrored, `x − (inner − x)`; a cyclic curve's wrapped neighbours `x[n−2] −
//! (x[n−1] − x[0])` and `x[1] + (x[n−1] − x[0])`.
//!
//! Largest differences from Blender over the cases (`tests/handles.rs`; a handle's frame measured against its key's
//! gap on that side, its value against the larger of the curve's value range and the handle's height above its key,
//! beyond one 32-bit step of Blender's stored number): the build's curves (CONT_ACCEL, AUTO_CLAMPED; `set_fcurve` and
//! `keyframe_points.insert`, 2 to 2,500 keys) 1.2e-6; CONT_ACCEL with AUTO handles 1.7e-6; without smoothing, every
//! handle type, 1.3e-5 (Blender turns an ALIGNED handle to its partner as stored in 32-bit floats; where the partner is
//! short and far from the origin that leaves a rounding's turn we follow only in part). Keys: exact. The frames of
//! AUTO, AUTO_CLAMPED and VECTOR handles: Blender's bits on every key of every case (35,258). Their values without
//! smoothing too (3,144 of 3,145), computed as Blender does in 32-bit floats: the slope `((y − yp)/a + (yn − y)/b)·0.5`,
//! `y ± slope·len`; an end key as a key between its neighbour and that neighbour mirrored through it; a handle past
//! its neighbour's value put exactly on it and the other turned by `(yn − y)/(hx − x)`. With smoothing the values are
//! Blender's bits on 94 % of the cases' handles and 99.7 % of a real build's (73,932 handles, `scene_file_bits`): the
//! 32-bit order of Blender's own solve is not found (neither a 64-bit solve nor the 32-bit forms tried reproduce it);
//! the rest differ by a few steps of a 32-bit float.
//!
//! An `Err` names what is not implemented: CONT_ACCEL with handle types other than all AUTO_CLAMPED or all AUTO (its
//! VECTOR sides become natural ends of the solve, FREE ones enter it with their own frames, mixed keys follow other
//! rules), CONT_ACCEL with AUTO handles on a cyclic curve (Blender's own periodic solve there strays from the exact one
//! by up to 1e-4 of a handle's height, 0.12 of the value range, where gaps differ a thousandfold), keys not normalised.
//!
//! Speed: 60,000 curves of 30 keys (CONT_ACCEL, AUTO_CLAMPED) in 50 to 60 ms on 12 threads (`recalc_handles_many`).

use std::cell::RefCell;

use anyhow::{bail, Result};
use rayon::prelude::*;

/// A handle's type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandleType {
    Free,
    Auto,
    Vector,
    Aligned,
    AutoClamped,
}

impl HandleType {
    /// From Blender's name (`Keyframe.handle_left_type`).
    pub fn from_blender(name: &str) -> Result<Self> {
        Ok(match name {
            "FREE" => Self::Free,
            "AUTO" => Self::Auto,
            "VECTOR" => Self::Vector,
            "ALIGNED" => Self::Aligned,
            "AUTO_CLAMPED" => Self::AutoClamped,
            _ => bail!("handles: unknown handle type {name:?}"),
        })
    }

    /// From RNA's enum value (`foreach_get("handle_left_type")`: FREE 0, AUTO 1, VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4).
    pub fn from_rna(v: u8) -> Result<Self> {
        Ok(match v {
            0 => Self::Free,
            1 => Self::Auto,
            2 => Self::Vector,
            3 => Self::Aligned,
            4 => Self::AutoClamped,
            _ => bail!("handles: unknown handle type {v}"),
        })
    }

    fn is_auto(self) -> bool {
        matches!(self, Self::Auto | Self::AutoClamped)
    }
}

/// A curve's `auto_smoothing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Smoothing {
    None,
    ContAccel,
}

impl Smoothing {
    /// From Blender's name (`FCurve.auto_smoothing`).
    pub fn from_blender(name: &str) -> Result<Self> {
        match name {
            "NONE" => Ok(Self::None),
            "CONT_ACCEL" => Ok(Self::ContAccel),
            _ => bail!("handles: unknown auto smoothing {name:?}"),
        }
    }
}

/// What lies beyond a curve's first and last keys, for its handles: its extrapolation, and whether it is cyclic (its
/// first modifier a Cycles modifier repeating without limits, `Ends::new`). A cyclic curve whose end keys are not all
/// automatic is handled as its extrapolation says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ends {
    pub linear: bool,
    pub cyclic: bool,
}

impl Ends {
    pub const CONSTANT: Self = Self { linear: false, cyclic: false };
    pub const LINEAR: Self = Self { linear: true, cyclic: false };
}

/// A Cycles curve modifier's settings that decide whether Blender treats the curve as cyclic.
#[derive(Clone, Copy, Debug)]
pub struct Cycles<'a> {
    pub mode_before: &'a str,
    pub mode_after: &'a str,
    pub cycles_before: i64,
    pub cycles_after: i64,
    pub use_restricted_range: bool,
    pub mute: bool,
    pub use_influence: bool,
}

impl Ends {
    /// From the curve's extrapolation and its FIRST modifier when that is a Cycles modifier (`None` otherwise: a
    /// Cycles modifier after another modifier does not make the curve cyclic). Cyclic when that Cycles modifier repeats
    /// (REPEAT or REPEAT_OFFSET) both ways without a count, has no restricted range, is not muted and has no influence
    /// set; its `active` flag does not matter.
    pub fn new(extrapolation: &str, first_cycles: Option<&Cycles>) -> Result<Self> {
        let linear = match extrapolation {
            "CONSTANT" => false,
            "LINEAR" => true,
            _ => bail!("handles: unknown extrapolation {extrapolation:?}"),
        };
        let Some(c) = first_cycles else { return Ok(Self { linear, cyclic: false }) };
        for m in [c.mode_before, c.mode_after] {
            if !matches!(m, "NONE" | "REPEAT" | "REPEAT_OFFSET" | "MIRROR") {
                bail!("handles: unknown Cycles mode {m:?}");
            }
        }
        let repeats = |m: &str| matches!(m, "REPEAT" | "REPEAT_OFFSET");
        let cyclic = repeats(c.mode_before)
            && repeats(c.mode_after)
            && c.cycles_before == 0
            && c.cycles_after == 0
            && !c.use_restricted_range
            && !c.mute
            && !c.use_influence;
        Ok(Self { linear, cyclic })
    }
}

/// A key `normalise_keys` keeps: the index of the key whose value, types, interpolation and stored handles it takes, and
/// its frame (move that key's stored handles by `frame - frames[from]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kept {
    pub from: usize,
    pub frame: f64,
}

/// Keys closer than this to the key kept before them are merged into it.
pub const MERGE_GAP: f64 = 0.01;

/// The keys `FCurve.update()` leaves, from the frames as written (in writing order): sorted, near keys merged (module
/// documentation). `Err` on a frame that is not finite.
pub fn normalise_keys(frames: &[f64]) -> Result<Vec<Kept>> {
    if let Some(i) = frames.iter().position(|f| !f.is_finite()) {
        bail!("handles: key {i} has frame {}", frames[i]);
    }
    let mut order: Vec<usize> = (0..frames.len()).collect();
    order.sort_by(|&a, &b| frames[a].total_cmp(&frames[b])); // stable
    let mut out: Vec<Kept> = Vec::with_capacity(frames.len());
    for i in order {
        let f = frames[i];
        match out.last_mut() {
            Some(k) if f - k.frame < MERGE_GAP => {
                let frame = if f.fract() == 0.0 { f } else { k.frame };
                *k = Kept { from: i, frame };
            }
            _ => out.push(Kept { from: i, frame: f }),
        }
    }
    Ok(out)
}

fn f32r(v: f64) -> f64 {
    v as f32 as f64
}

/// Every key's handles as `FCurve.update()` leaves them: `handles[i] = [left frame, left value, right frame, right
/// value]`, read for FREE and ALIGNED handles (and a single key's), written for all. The keys must be as
/// `normalise_keys` leaves them (sorted, gaps of 0.01 or more), their frames and values Blender's 32-bit numbers.
pub fn recalc_handles(
    frames: &[f64],
    values: &[f64],
    left: &[HandleType],
    right: &[HandleType],
    smoothing: Smoothing,
    ends: Ends,
    handles: &mut [[f64; 4]],
) -> Result<()> {
    let n = frames.len();
    if values.len() != n || left.len() != n || right.len() != n || handles.len() != n {
        bail!(
            "handles: {n} frames, {} values, {} left and {} right types, {} handles",
            values.len(),
            left.len(),
            right.len(),
            handles.len()
        );
    }
    if let Some(i) = frames.windows(2).position(|w| !(w[1] - w[0] >= MERGE_GAP)) {
        bail!(
            "handles: keys not normalised (key {i} at {}, then {}): FCurve.update merges or sorts them first, normalise_keys",
            frames[i],
            frames[i + 1]
        );
    }
    if let Some(i) = (0..n).find(|&i| !values[i].is_finite() || !frames[i].is_finite()) {
        bail!("handles: key {i} at frame {} has value {}", frames[i], values[i]);
    }
    if n >= 2 && matches!(smoothing, Smoothing::ContAccel) {
        // Every handle is written from the keys alone (the stored ones are not read), rounded to 32 bits.
        let all = |t: HandleType| left.iter().chain(right).all(|&u| u == t);
        if all(HandleType::AutoClamped) {
            return cont_accel(frames, values, true, ends, handles);
        } else if all(HandleType::Auto) {
            if ends.cyclic {
                bail!("handles: CONT_ACCEL smoothing of AUTO handles on a cyclic curve is not implemented");
            }
            return cont_accel(frames, values, false, ends, handles);
        }
        let kinds = mixed_types(left, right);
        bail!("handles: CONT_ACCEL smoothing with handle types {kinds} is not implemented (only all AUTO_CLAMPED or all AUTO)");
    }
    for (h, &x) in handles.iter_mut().zip(frames) {
        correct_stored(h, x);
    }
    if n >= 2 {
        none(frames, values, left, right, ends, handles);
    }
    round_all(handles);
    Ok(())
}

/// One curve of a batch: its keys `start..start + count` of the batch's arrays.
#[derive(Clone, Copy, Debug)]
pub struct CurveRange {
    pub start: usize,
    pub count: usize,
    pub smoothing: Smoothing,
    pub ends: Ends,
}

/// `recalc_handles` over many curves in parallel, each writing its keys' rows of `handles`. The curves' ranges must not
/// overlap. `Err` names the first curve (by index) that fails.
pub fn recalc_handles_many(
    frames: &[f64],
    values: &[f64],
    left: &[HandleType],
    right: &[HandleType],
    curves: &[CurveRange],
    handles: &mut [[f64; 4]],
) -> Result<()> {
    recalc_handles_many_init(frames, values, left, right, curves, None, handles)
}

/// [`recalc_handles_many`], each curve's stored handles first set to `init` (when given) on the thread computing it.
pub fn recalc_handles_many_init(
    frames: &[f64],
    values: &[f64],
    left: &[HandleType],
    right: &[HandleType],
    curves: &[CurveRange],
    init: Option<[f64; 4]>,
    handles: &mut [[f64; 4]],
) -> Result<()> {
    let n = frames.len();
    if values.len() != n || left.len() != n || right.len() != n || handles.len() != n {
        bail!("handles: batch arrays of different lengths");
    }
    let mut order: Vec<usize> = (0..curves.len()).collect();
    order.sort_by_key(|&c| curves[c].start);
    let mut slices: Vec<(usize, &mut [[f64; 4]])> = Vec::with_capacity(curves.len());
    let mut rest = handles;
    let mut at = 0;
    for c in order {
        let r = curves[c];
        if r.start < at || r.start + r.count > n {
            bail!("handles: curve {c} (keys {}..{}) overlaps another or runs past the keys", r.start, r.start + r.count);
        }
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(r.start - at);
        let (mine, tail) = tail.split_at_mut(r.count);
        slices.push((c, mine));
        rest = tail;
        at = r.start + r.count;
    }
    let first_err = slices
        .into_par_iter()
        .filter_map(|(c, h)| {
            let r = curves[c];
            let k = r.start..r.start + r.count;
            if let Some(t) = init {
                h.fill(t);
            }
            recalc_handles(&frames[k.clone()], &values[k.clone()], &left[k.clone()], &right[k], r.smoothing, r.ends, h)
                .err()
                .map(|e| (c, e))
        })
        .min_by_key(|(c, _)| *c);
    match first_err {
        Some((c, e)) => Err(e.context(format!("handles: curve {c}"))),
        None => Ok(()),
    }
}

fn mixed_types(left: &[HandleType], right: &[HandleType]) -> String {
    let mut seen: Vec<HandleType> = Vec::new();
    for &t in left.iter().chain(right) {
        if !seen.contains(&t) {
            seen.push(t);
        }
    }
    let name = |t: &HandleType| match t {
        HandleType::Free => "FREE",
        HandleType::Auto => "AUTO",
        HandleType::Vector => "VECTOR",
        HandleType::Aligned => "ALIGNED",
        HandleType::AutoClamped => "AUTO_CLAMPED",
    };
    seen.iter().map(name).collect::<Vec<_>>().join(", ")
}

fn round_all(handles: &mut [[f64; 4]]) {
    for h in handles {
        for v in h.iter_mut() {
            *v = f32r(*v);
        }
    }
}

/// A stored pair on the wrong sides of its key swapped; one on the wrong side moved onto the key's frame.
fn correct_stored(h: &mut [f64; 4], x: f64) {
    if h[0] > x && h[2] < x {
        h.swap(0, 2);
        h.swap(1, 3);
    } else {
        if h[0] > x {
            h[0] = x;
        }
        if h[2] < x {
            h[2] = x;
        }
    }
}

/// The key before key 0 and after key n-1 across a cycle.
fn wrapped(frames: &[f64], values: &[f64], i: usize) -> ([f64; 2], [f64; 2]) {
    let n = frames.len();
    // Frames in Blender's 32-bit arithmetic.
    let dx = frames[n - 1] as f32 - frames[0] as f32;
    let dy = values[n - 1] - values[0];
    let prev = if i == 0 {
        [(frames[n - 2] as f32 - dx) as f64, values[n - 2] - dy]
    } else {
        [frames[i - 1], values[i - 1]]
    };
    let next = if i == n - 1 { [(frames[1] as f32 + dx) as f64, values[1] + dy] } else { [frames[i + 1], values[i + 1]] };
    (prev, next)
}

fn none(frames: &[f64], values: &[f64], left: &[HandleType], right: &[HandleType], ends: Ends, handles: &mut [[f64; 4]]) {
    use HandleType::*;
    let n = frames.len();
    let cyclic = ends.cyclic
        && left[0].is_auto()
        && right[0].is_auto()
        && left[n - 1].is_auto()
        && right[n - 1].is_auto();
    for i in 0..n {
        let (x, y) = (frames[i], values[i]);
        let (tl, tr) = (left[i], right[i]);
        let h = &mut handles[i];
        let (prev, next) = if cyclic {
            let (p, q) = wrapped(frames, values, i);
            (Some(p), Some(q))
        } else {
            (
                (i > 0).then(|| [frames[i - 1], values[i - 1]]),
                (i + 1 < n).then(|| [frames[i + 1], values[i + 1]]),
            )
        };
        // In Blender's 32-bit order. An end key is a key between its neighbour and that neighbour mirrored through it
        // (`p = 2·key − neighbour`); its slope is 0 when the extrapolation is CONSTANT and both handles automatic.
        let (xf, yf) = (x as f32, y as f32);
        let mirror = |o: [f64; 2]| [2.0 * xf - o[0] as f32, 2.0 * yf - o[1] as f32];
        let f32s = |o: [f64; 2]| [o[0] as f32, o[1] as f32];
        let flat_end = (prev.is_none() || next.is_none()) && !ends.linear && tl.is_auto() && tr.is_auto();
        let (p, q) = match (prev, next) {
            (Some(p), Some(q)) => (f32s(p), f32s(q)),
            (Some(p), None) => (f32s(p), mirror(p)),
            (None, Some(q)) => (mirror(q), f32s(q)),
            (None, None) => unreachable!("two keys or more"),
        };
        // Inner handles `x ± min(gap, 5·other)/2.5614`, the slope the mean of the two segments' slopes.
        let (a, b) = (xf - p[0], q[0] - xf);
        let (len_l, len_r) = (a.min(5.0 * b) / 2.5614f32, b.min(5.0 * a) / 2.5614f32);
        let slope = if flat_end { 0.0 } else { ((yf - p[1]) / a + (q[1] - yf) / b) * 0.5 };
        let mut hf = [h[0] as f32, h[1] as f32, h[2] as f32, h[3] as f32];
        if tl.is_auto() {
            hf[0] = xf - len_l;
            hf[1] = yf - slope * len_l;
        }
        if tr.is_auto() {
            hf[2] = xf + len_r;
            hf[3] = yf + slope * len_r;
        }
        if tl == AutoClamped || tr == AutoClamped {
            if (yf - p[1]) * (q[1] - yf) <= 0.0 {
                if tl == AutoClamped {
                    hf[1] = yf;
                }
                if tr == AutoClamped {
                    hf[3] = yf;
                }
            } else {
                // A handle past its neighbour's value is put on it; the key's other handle turned onto that slope.
                if tl == AutoClamped && (hf[1] - yf).abs() > (p[1] - yf).abs() {
                    let s = (p[1] - yf) / (hf[0] - xf);
                    hf[1] = p[1];
                    hf[3] = yf + s * (hf[2] - xf);
                }
                if tr == AutoClamped && (hf[3] - yf).abs() > (q[1] - yf).abs() {
                    let s = (q[1] - yf) / (hf[2] - xf);
                    hf[3] = q[1];
                    hf[1] = yf + s * (hf[0] - xf);
                }
            }
        }
        *h = [hf[0] as f64, hf[1] as f64, hf[2] as f64, hf[3] as f64];
        // VECTOR: a third of the way to the neighbour (at an end key, the outer one to the mirrored neighbour),
        // `key + (neighbour − key)·(1/3)`.
        let toward = |o: [f32; 2]| [(xf + (o[0] - xf) * (1.0f32 / 3.0)) as f64, (yf + (o[1] - yf) * (1.0f32 / 3.0)) as f64];
        let (vl, vr) = (toward(p), toward(q));
        if tl == Vector {
            h[0] = vl[0];
            h[1] = vl[1];
        }
        if tr == Vector {
            h[2] = vr[0];
            h[3] = vr[1];
        }
        // Blender aligns to the other handle as it has stored it, in 32-bit floats.
        for v in h.iter_mut() {
            *v = f32r(*v);
        }
        if tr == Aligned && tl != Free {
            align(h, x, y, 2);
        } else if tl == Aligned && tr != Free && tr != Aligned {
            align(h, x, y, 0);
        }
    }
    // Cyclic ends that are an extreme across the cycle: an AUTO_CLAMPED handle on either end key flattens all four.
    let ends4 = [left[0], right[0], left[n - 1], right[n - 1]];
    if cyclic
        && ends4.contains(&AutoClamped)
        && (values[n - 1] - values[n - 2]) * (values[1] - values[0]) <= 0.0
    {
        for i in [0, n - 1] {
            handles[i][1] = values[i];
            handles[i][3] = values[i];
        }
    }
}

/// Turns handle `side` (0 left, 2 right) to point opposite the other, keeping its length (1 when it has none).
fn align(h: &mut [f64; 4], x: f64, y: f64, side: usize) {
    let other = 2 - side;
    let mut len = (h[side] - x).hypot(h[side + 1] - y);
    if len == 0.0 {
        len = 1.0;
    }
    let (dx, dy) = (x - h[other], y - h[other + 1]);
    let dl = dx.hypot(dy);
    if dl > 0.0 {
        h[side] = x + dx / dl * len;
        h[side + 1] = y + dy / dl * len;
    }
}

/// Second derivative of `y` by `x` of a cubic Bezier segment at its end (`t = 1`) or start, as `c + cj m_j + ck m_k`
/// where the inner control values are `Y1 = y_j + m_j rj`, `Y2 = y_k - m_k lk`.
struct Seg {
    end: [f64; 3],
    start: [f64; 3],
}

fn seg(x: [f64; 4], yj: f64, yk: f64, rj: f64, lk: f64) -> Seg {
    let [x0, x1, x2, x3] = x;
    // end: f'' = (Y''·X' − Y'·X'') / X'^3, X' = 3(X3 − X2), X'' = 6(X3 − 2X2 + X1),
    // Y' = 3 lk m_k, Y'' = 6(yj − yk + 2 lk m_k + rj m_j).
    let (p, q) = (3.0 * (x3 - x2), 6.0 * (x3 - 2.0 * x2 + x1));
    let p3 = p * p * p;
    let end = [6.0 * (yj - yk) * p / p3, 6.0 * rj * p / p3, (12.0 * lk * p - 3.0 * lk * q) / p3];
    // start: X' = 3(X1 − X0), X'' = 6(X0 − 2X1 + X2), Y' = 3 rj m_j, Y'' = 6(yk − yj − 2 rj m_j − lk m_k).
    let (p, q) = (3.0 * (x1 - x0), 6.0 * (x0 - 2.0 * x1 + x2));
    let p3 = p * p * p;
    let start = [6.0 * (yk - yj) * p / p3, (-12.0 * rj * p - 3.0 * rj * q) / p3, -6.0 * lk * p / p3];
    Seg { end, start }
}

/// `cont_accel`'s buffers, one set per thread, reused from curve to curve: a curve's solve allocates nothing once
/// they have grown to its size.
#[derive(Default)]
struct Work {
    /// Per segment: a third of its frame gap, in 64 bits and in Blender's 32-bit frames.
    third: Vec<f64>,
    third32: Vec<f32>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    hx_l: Vec<f64>,
    hx_r: Vec<f64>,
    sys: Tri,
    solve: BoxWork,
}

thread_local! {
    static WORK: RefCell<Work> = RefCell::new(Work::default());
}

fn refill<T: Clone>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

/// Every key's handles under CONT_ACCEL smoothing (all AUTO_CLAMPED when `clamped`, else all AUTO), rounded to 32
/// bits: every row of `handles` written.
fn cont_accel(frames: &[f64], values: &[f64], clamped: bool, ends: Ends, handles: &mut [[f64; 4]]) -> Result<()> {
    WORK.with(|w| cont_accel_in(&mut w.borrow_mut(), frames, values, clamped, ends, handles))
}

fn cont_accel_in(
    w: &mut Work,
    frames: &[f64],
    values: &[f64],
    clamped: bool,
    ends: Ends,
    handles: &mut [[f64; 4]],
) -> Result<()> {
    let n = frames.len();
    let cyclic = ends.cyclic;
    let nv = if cyclic { n - 1 } else { n };
    // A key's unknown: a cyclic curve's last key is its first.
    let var = |i: usize| if cyclic && i == n - 1 { 0 } else { i };
    let Work { third, third32, lo, hi, hx_l, hx_r, sys, solve } = w;
    // Each key's handle offsets in frames: a third of its segments (an end key: of its one segment, both sides).
    third.clear();
    third.extend(frames.windows(2).map(|p| (p[1] - p[0]) / 3.0));
    let third: &[f64] = third;
    let len_l = |i: usize| third[i.max(1) - 1];
    let len_r = |i: usize| third[i.min(n - 2)];
    // Bounds of each slope.
    refill(lo, nv, f64::NEG_INFINITY);
    refill(hi, nv, f64::INFINITY);
    if !cyclic && !ends.linear {
        for v in [0, nv - 1] {
            lo[v] = 0.0;
            hi[v] = 0.0;
        }
    }
    if clamped {
        for v in 0..nv {
            let (prev, next, ll) = if cyclic {
                let (p, q) = wrapped(frames, values, v);
                (p, q, if v == 0 { third[n - 2] } else { len_l(v) })
            } else if v == 0 || v == n - 1 {
                continue;
            } else {
                ([frames[v - 1], values[v - 1]], [frames[v + 1], values[v + 1]], len_l(v))
            };
            let y = values[v];
            for (dy, len) in [(y - prev[1], ll), (next[1] - y, len_r(v))] {
                if dy > 0.0 {
                    lo[v] = lo[v].max(0.0);
                    hi[v] = hi[v].min(dy / len);
                } else if dy < 0.0 {
                    hi[v] = hi[v].min(0.0);
                    lo[v] = lo[v].max(dy / len);
                } else {
                    lo[v] = lo[v].max(0.0);
                    hi[v] = hi[v].min(0.0);
                }
            }
        }
    }
    let (lo, hi): (&[f64], &[f64]) = (lo, hi);
    let locked = |v: usize| lo[v] == hi[v];
    // Output offsets; a cyclic curve's ends held flat reach across the cycle.
    let flat_ends = cyclic && clamped && locked(0);
    let out_l = |i: usize| if flat_ends && i == 0 { third[n - 2] } else { len_l(i) };
    let out_r = |i: usize| if flat_ends && i == n - 1 { third[0] } else { len_r(i) };
    // Frames as Blender stores them, in its 32-bit order: inner `x ± gap/3`; an end key's outer one from the key
    // mirrored through it (`p = 2x − neighbour`, `x + (p − x)/3`), but the inner handle mirrored (`x − (inner − x)`)
    // at a LINEAR curve's ends when it has three keys or more; a cyclic curve's ends held flat reach across the cycle.
    let xf = |i: usize| frames[i] as f32;
    third32.clear();
    third32.extend(frames.windows(2).map(|p| (p[1] as f32 - p[0] as f32) / 3.0));
    refill(hx_l, n, 0.0);
    refill(hx_r, n, 0.0);
    for i in 1..n - 1 {
        let x = xf(i);
        hx_l[i] = (x - third32[i - 1]) as f64;
        hx_r[i] = (x + third32[i]) as f64;
    }
    for i in [0, n - 1] {
        let x = xf(i);
        let nb = if i == 0 { xf(1) } else { xf(n - 2) };
        let inner = x + (nb - x) / 3.0;
        let outer = if flat_ends {
            if i == 0 {
                x - (x - wrapped(frames, values, 0).0[0] as f32) / 3.0
            } else {
                x + (wrapped(frames, values, n - 1).1[0] as f32 - x) / 3.0
            }
        } else if cyclic || (ends.linear && n >= 3) {
            x - (inner - x)
        } else {
            x + ((2.0 * x - nb) - x) / 3.0
        };
        let (l, r) = if i == 0 { (outer, inner) } else { (inner, outer) };
        hx_l[i] = l as f64;
        hx_r[i] = r as f64;
    }
    // The rows: at key v, f''(end of the segment before) − f''(start of the segment after) = 0; an end of a LINEAR
    // curve: the one segment's f'' = 0. Row v: sub·m[v-1] + diag·m[v] + sup·m[v+1] = rhs (indices mod nv if cyclic).
    // Below 3 unknowns a cyclic system folds its wrap into its rows (`Tri::add`); otherwise a segment's unknowns are
    // each other's neighbours below and above.
    sys.reset(nv, cyclic);
    let direct = !cyclic || nv >= 3;
    for s in 0..n - 1 {
        let (j, k) = (s, s + 1);
        let (vj, vk) = (var(j), var(k));
        let t = third[s];
        let x1 = if locked(vj) { hx_r[j] } else { frames[j] + t };
        let x2 = if locked(vk) { hx_l[k] } else { frames[k] - t };
        let g = seg([frames[j], x1, x2, frames[k]], values[j], values[k], t, t);
        // + f''_end of segment s in row vk; − f''_start in row vj.
        if direct {
            sys.sub[vk] += g.end[1];
            sys.diag[vk] += g.end[2];
            sys.rhs[vk] -= g.end[0];
            sys.diag[vj] += -g.start[1];
            sys.sup[vj] += -g.start[2];
            sys.rhs[vj] += g.start[0];
        } else {
            sys.add(vk, vj, g.end[1]);
            sys.add(vk, vk, g.end[2]);
            sys.rhs[vk] -= g.end[0];
            sys.add(vj, vj, -g.start[1]);
            sys.add(vj, vk, -g.start[2]);
            sys.rhs[vj] += g.start[0];
        }
    }
    sys.solve_box(lo, hi, solve)?;
    let m = &solve.m;
    // The frames are 32-bit numbers already.
    for i in 0..n {
        let s = m[var(i)];
        let y = values[i];
        handles[i] = [hx_l[i], f32r(y - s * out_l(i)), hx_r[i], f32r(y + s * out_r(i))];
    }
    Ok(())
}

/// A tridiagonal system, cyclic or not: row `i` has `sub[i]` on `i-1`, `diag[i]`, `sup[i]` on `i+1` (mod n when
/// cyclic; a cyclic system of 1 or 2 unknowns folds its wrap into these).
#[derive(Default)]
struct Tri {
    n: usize,
    cyclic: bool,
    sub: Vec<f64>,
    diag: Vec<f64>,
    sup: Vec<f64>,
    rhs: Vec<f64>,
}

/// Where an unknown of `Tri::solve_box` stands: free, or held at its lower or upper bound.
#[derive(Clone, Copy, PartialEq, Default)]
enum Side {
    #[default]
    Free,
    Lo,
    Hi,
}

/// `Tri::solve_box`'s buffers; the solution in `m`.
#[derive(Default)]
struct BoxWork {
    m: Vec<f64>,
    state: Vec<Side>,
    fixed: Vec<bool>,
    val: Vec<f64>,
    cp: Vec<f64>,
    dp: Vec<f64>,
    /// The round's unknowns whose state is wrong, by index, each with the state it takes.
    bad: Vec<(usize, Side)>,
    next_bad: Vec<(usize, Side)>,
    /// The unknowns whose state the round changed, by index; the stretches of rows to solve again.
    moved: Vec<usize>,
    runs: Vec<(usize, usize)>,
}

impl Tri {
    /// `n` unknowns, every coefficient 0.
    fn reset(&mut self, n: usize, cyclic: bool) {
        self.n = n;
        self.cyclic = cyclic;
        for v in [&mut self.sub, &mut self.diag, &mut self.sup, &mut self.rhs] {
            refill(v, n, 0.0);
        }
    }

    /// Adds `a` to the coefficient of unknown `col` in row `row` (`col` is `row` or a neighbour, mod n if cyclic).
    fn add(&mut self, row: usize, col: usize, a: f64) {
        let n = self.n;
        if col == row {
            self.diag[row] += a;
        } else if n == 2 && self.cyclic {
            // Both neighbours are the other unknown: keep it in `sup` of row 0 and `sub` of row 1.
            if row == 0 {
                self.sup[0] += a;
            } else {
                self.sub[1] += a;
            }
        } else if (self.cyclic && (col + 1) % n == row) || (!self.cyclic && col + 1 == row) {
            self.sub[row] += a;
        } else {
            self.sup[row] += a;
        }
    }

    /// The row's value `A m` at `m`.
    fn row_dot(&self, i: usize, m: &[f64]) -> (f64, f64) {
        let n = self.n;
        let mut s = self.diag[i] * m[i];
        let mut abs = (self.diag[i] * m[i]).abs();
        if n == 1 {
            return (s, abs);
        }
        if n == 2 && self.cyclic {
            let o = if i == 0 { self.sup[0] } else { self.sub[1] } * m[1 - i];
            return (s + o, abs + o.abs());
        }
        if i > 0 || self.cyclic {
            let t = self.sub[i] * m[(i + n - 1) % n];
            s += t;
            abs += t.abs();
        }
        if i + 1 < n || self.cyclic {
            let t = self.sup[i] * m[(i + 1) % n];
            s += t;
            abs += t.abs();
        }
        (s, abs)
    }

    /// Solves with the unknowns in `fixed` held at `val`: their rows replaced by identity rows.
    fn solve_with(&self, fixed: &[bool], val: &[f64], out: &mut [f64]) -> Result<()> {
        let n = self.n;
        let mut a = vec![0.0; n];
        let mut b = vec![0.0; n];
        let mut c = vec![0.0; n];
        let mut d = vec![0.0; n];
        for i in 0..n {
            if fixed[i] {
                b[i] = 1.0;
                d[i] = val[i];
            } else {
                a[i] = self.sub[i];
                b[i] = self.diag[i];
                c[i] = self.sup[i];
                d[i] = self.rhs[i];
            }
        }
        if n == 1 {
            out[0] = d[0] / b[0];
        } else if n == 2 && self.cyclic {
            // [b0 c0; a1 b1]
            let det = b[0] * b[1] - c[0] * a[1];
            if det == 0.0 {
                bail!("handles: the CONT_ACCEL system is singular");
            }
            out[0] = (d[0] * b[1] - c[0] * d[1]) / det;
            out[1] = (b[0] * d[1] - a[1] * d[0]) / det;
        } else if !self.cyclic {
            a[0] = 0.0;
            c[n - 1] = 0.0;
            thomas(&a, &b, &c, &d, out)?;
        } else {
            // Sherman–Morrison: A = T + u vᵀ with u = (γ, 0.., a0), v = (1, 0.., c_{n-1}/γ).
            let (a0, cn) = (a[0], c[n - 1]);
            let gamma = -b[0];
            let mut bb = b.clone();
            bb[0] -= gamma;
            bb[n - 1] -= cn * a0 / gamma;
            let mut aa = a.clone();
            aa[0] = 0.0;
            let mut cc = c.clone();
            cc[n - 1] = 0.0;
            let mut y = vec![0.0; n];
            thomas(&aa, &bb, &cc, &d, &mut y)?;
            let mut u = vec![0.0; n];
            u[0] = gamma;
            u[n - 1] = cn;
            let mut z = vec![0.0; n];
            thomas(&aa, &bb, &cc, &u, &mut z)?;
            let fact = (y[0] + a0 * y[n - 1] / gamma) / (1.0 + z[0] + a0 * z[n - 1] / gamma);
            for i in 0..n {
                out[i] = y[i] - fact * z[i];
            }
        }
        Ok(())
    }

    /// The unknowns `m` within `lo..=hi` where each row's residual `A m − rhs` is 0 for an unknown strictly inside its
    /// bounds, ≥ 0 at its lower bound and ≤ 0 at its upper one (the minimum of the bending energy, whose gradient the
    /// rows are). Block principal pivoting (Júdice and Pires), falling back to single pivots where blocks stall. The
    /// solution in `w.m`.
    fn solve_box(&self, lo: &[f64], hi: &[f64], w: &mut BoxWork) -> Result<()> {
        let n = self.n;
        let BoxWork { m, state, fixed, val, cp, dp, bad, next_bad, moved, runs } = w;
        state.clear();
        state.extend((0..n).map(|i| if lo[i] == hi[i] { Side::Lo } else { Side::Free }));
        refill(m, n, 0.0);
        refill(cp, n, 0.0);
        refill(dp, n, 0.0);
        fixed.clear();
        fixed.extend(state.iter().map(|&s| s != Side::Free));
        val.clear();
        val.extend((0..n).map(|i| if state[i] == Side::Lo { lo[i] } else { 0.0 }));
        // A non-cyclic system of 2 unknowns or more is solved by Thomas' sweep, which a fixed row cuts in two: the
        // unknowns between two fixed rows (or an end) come out with the same bits whatever lies beyond them. After
        // the first solve only the stretches holding an unknown whose state changed are solved again, and only the
        // rows those stretches reach (theirs and one beyond each end) are checked again: every other row's verdict
        // stands.
        let local = !self.cyclic && n >= 2;
        let mut best = usize::MAX;
        let mut tries = 3;
        for round in 0..(20 * n + 50) {
            if !local {
                self.solve_with(fixed, val, m)?;
                bad.clear();
                bad.extend((0..n).filter_map(|i| self.verdict(i, state[i], m, lo, hi).map(|s| (i, s))));
            } else if round == 0 {
                let mut s = 0;
                for i in 1..n {
                    if fixed[i] || i == n - 1 {
                        self.thomas_range(s, i, fixed, val, m, cp, dp)?;
                        s = i;
                    }
                }
                bad.clear();
                bad.extend((0..n).filter_map(|i| self.verdict(i, state[i], m, lo, hi).map(|s| (i, s))));
            } else {
                for &(s, e) in runs.iter() {
                    self.thomas_range(s, e, fixed, val, m, cp, dp)?;
                }
                // The rows to check again, runs of them merged, with the verdicts outside them kept, in order.
                next_bad.clear();
                let mut k = 0;
                let mut r = 0;
                while r < runs.len() {
                    let a = runs[r].0.saturating_sub(1);
                    let mut b = (runs[r].1 + 1).min(n - 1);
                    r += 1;
                    while r < runs.len() && runs[r].0.saturating_sub(1) <= b + 1 {
                        b = b.max((runs[r].1 + 1).min(n - 1));
                        r += 1;
                    }
                    while k < bad.len() && bad[k].0 < a {
                        next_bad.push(bad[k]);
                        k += 1;
                    }
                    while k < bad.len() && bad[k].0 <= b {
                        k += 1;
                    }
                    next_bad.extend((a..=b).filter_map(|i| self.verdict(i, state[i], m, lo, hi).map(|s| (i, s))));
                }
                next_bad.extend_from_slice(&bad[k..]);
                std::mem::swap(bad, next_bad);
            }
            if bad.is_empty() {
                return Ok(());
            }
            moved.clear();
            if bad.len() < best {
                best = bad.len();
                tries = 3;
                moved.extend(bad.iter().map(|&(i, _)| i));
            } else if tries > 0 {
                tries -= 1;
                moved.extend(bad.iter().map(|&(i, _)| i));
            } else {
                moved.push(bad.last().expect("not empty").0);
            }
            let mut b = 0;
            for &i in moved.iter() {
                while bad[b].0 != i {
                    b += 1;
                }
                let s = bad[b].1;
                state[i] = s;
                fixed[i] = s != Side::Free;
                val[i] = match s {
                    Side::Lo => lo[i],
                    Side::Hi => hi[i],
                    Side::Free => 0.0,
                };
            }
            if local {
                // The stretches (between consecutive fixed rows or ends) holding a moved unknown, in order.
                runs.clear();
                let start = |c: usize| (1..c).rev().find(|&p| fixed[p]).unwrap_or(0);
                let end = |c: usize| (c + 1..n - 1).find(|&q| fixed[q]).unwrap_or(n - 1);
                for &c in moved.iter() {
                    if let Some(&(s, e)) = runs.last() {
                        if s < c && c < e {
                            continue;
                        }
                    }
                    let mut push = |run: (usize, usize)| {
                        if runs.last() != Some(&run) {
                            runs.push(run);
                        }
                    };
                    if c == 0 || c == n - 1 || fixed[c] {
                        if c > 0 {
                            push((start(c), c));
                        }
                        if c < n - 1 {
                            push((c, end(c)));
                        }
                    } else {
                        push((start(c), end(c)));
                    }
                }
            }
        }
        bail!("handles: the CONT_ACCEL solve did not settle")
    }

    /// The state unknown `i` takes when its state `st` is wrong at `m`; `None` when it is right (or the unknown is
    /// locked: its bounds equal).
    fn verdict(&self, i: usize, st: Side, m: &[f64], lo: &[f64], hi: &[f64]) -> Option<Side> {
        if lo[i] == hi[i] {
            return None;
        }
        match st {
            Side::Free => {
                if m[i] < lo[i] {
                    Some(Side::Lo)
                } else if m[i] > hi[i] {
                    Some(Side::Hi)
                } else {
                    None
                }
            }
            Side::Lo | Side::Hi => {
                let (am, abs) = self.row_dot(i, m);
                let g = am - self.rhs[i];
                let tol = 1e-11 * (abs + self.rhs[i].abs());
                ((st == Side::Lo && g < -tol) || (st == Side::Hi && g > tol)).then_some(Side::Free)
            }
        }
    }

    /// `solve_with`'s sweep (`thomas`) over rows `s..=e` alone, into `m[s..=e]`: row `s` is the first row or a fixed
    /// one, row `e` the last or a fixed one, so the rows beyond add nothing (a fixed row's sweep values are its own).
    #[allow(clippy::too_many_arguments)]
    fn thomas_range(
        &self,
        s: usize,
        e: usize,
        fixed: &[bool],
        val: &[f64],
        m: &mut [f64],
        cp: &mut [f64],
        dp: &mut [f64],
    ) -> Result<()> {
        let n = self.n;
        let row = |i: usize| {
            if fixed[i] {
                (0.0, 1.0, 0.0, val[i])
            } else {
                (if i == 0 { 0.0 } else { self.sub[i] }, self.diag[i], if i + 1 == n { 0.0 } else { self.sup[i] }, self.rhs[i])
            }
        };
        let (_, b, c, d) = row(s);
        if b == 0.0 {
            bail!("handles: the CONT_ACCEL system is singular");
        }
        cp[s] = c / b;
        dp[s] = d / b;
        for i in s + 1..=e {
            let (a, b, c, d) = row(i);
            let den = b - a * cp[i - 1];
            if den == 0.0 {
                bail!("handles: the CONT_ACCEL system is singular");
            }
            cp[i] = c / den;
            dp[i] = (d - a * dp[i - 1]) / den;
        }
        m[e] = dp[e];
        for i in (s..e).rev() {
            m[i] = dp[i] - cp[i] * m[i + 1];
        }
        Ok(())
    }
}

fn thomas(a: &[f64], b: &[f64], c: &[f64], d: &[f64], x: &mut [f64]) -> Result<()> {
    let n = b.len();
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    let mut den = b[0];
    if den == 0.0 {
        bail!("handles: the CONT_ACCEL system is singular");
    }
    cp[0] = c[0] / den;
    dp[0] = d[0] / den;
    for i in 1..n {
        den = b[i] - a[i] * cp[i - 1];
        if den == 0.0 {
            bail!("handles: the CONT_ACCEL system is singular");
        }
        cp[i] = c[i] / den;
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den;
    }
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    Ok(())
}
