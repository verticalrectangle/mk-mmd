//! Bezier handles: what Blender's `FCurve.update()` leaves in `keyframe_points[i].handle_left` / `handle_right`, and
//! what it does to the keys themselves (`normalise_keys`).
//!
//! **The keys** (`normalise_keys`, found from recorded numbers: `tests/blender/handles_cases.py`). `update()` sorts the
//! keys by frame (stable: of keys on one frame the one written later stays later) and merges a key into the key kept
//! before it when its frame is less than 0.01 after that key's frame: the later key replaces the kept one (value,
//! handle types, interpolation, stored handles) and is moved to the kept key's frame, unless the later key's own frame
//! is a whole number, which is then kept; its stored handles move with it. The next key is compared with the merged
//! key's frame, so a run of keys 0.004 apart collapses into keys 0.01 or more apart. Keys at 2.0, 2.004, 2.008 become
//! one key at 2.0 with the value written at 2.008; 1.995, 2.0 one key at 2.0; 2.495, 2.5 one at 2.495.
//! (`keyframe_points.insert` replaces a key within 0.01 itself, keeping the existing key's frame: that is the
//! insert's, not `update`'s.) Handle types and interpolations are not changed.
//!
//! **The handles** (`recalc_handles`) are Blender 4.2's own computation, step for step in its 32-bit floats (its
//! `sort_time_fcurve`, `BKE_fcurve_handles_recalc_ex`, `calchandleNurb_intern`, `BKE_nurb_handle_smooth_fcurve` and
//! `BLI_tridiagonal_solve`, which alone works in 64 bits inside), so the stored numbers are Blender's bit for bit:
//! - Stored handles on the wrong sides of their key are swapped; one on the wrong side is moved onto the key's frame.
//! - First pass, each key from its neighbours' keys (an end key's missing neighbour: the other one mirrored through
//!   it; a cyclic curve's: the key across the cycle, shifted by a cycle): AUTO and AUTO_CLAMPED handles on the line
//!   whose slope is the mean of the two segments' slopes, `gap/2.5614` from the key (without smoothing the gap is at
//!   most five times the other side's; with smoothing the handle is a third of its gap, as Blender's
//!   `gap·2 / ((6/2.5614)·2.5614)` rounds it); AUTO_CLAMPED: flat at a local extreme (the key is then fixed for the
//!   smoothing pass), else a handle past its neighbour's value is put on it and the key's other handle turned onto
//!   that slope; VECTOR a third of the way to the neighbour; ALIGNED turned opposite the other handle at its own
//!   length (the keys as made selected: the right handle first). An end key with both handles automatic is flat and
//!   fixed when the extrapolation is CONSTANT; on a cyclic curve, when either end key was fixed, both are flat.
//! - Smoothing (`auto_smoothing` CONT_ACCEL): every run of keys with both handles automatic and not fixed, between
//!   fixed keys or other handle types (or the curve's ends), has its handle heights solved together for a continuous
//!   second derivative, with AUTO_CLAMPED heights held to their neighbours' values by Blender's own lock-and-release
//!   iteration (`solve_with_limits`), which is not the energy minimum in every case; a fixed key's handle enters with
//!   its own height and its frame's distance from a third of the gap.
//!
//! An `Err`: keys not normalised, a frame or value not finite.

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

/// Every key's handles as `FCurve.update()` leaves them: `handles[i] = [left frame, left value, right frame, right
/// value]`, read for FREE and ALIGNED handles (and a single key's), written for all. The keys must be as
/// `normalise_keys` leaves them (sorted, gaps of 0.01 or more), their frames, values and stored handles Blender's
/// 32-bit numbers.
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
    WORK.with(|w| {
        let w = &mut *w.borrow_mut();
        w.bez.clear();
        w.bez.extend((0..n).map(|i| {
            let h = handles[i];
            Bez {
                v: [[h[0] as f32, h[1] as f32], [frames[i] as f32, values[i] as f32], [h[2] as f32, h[3] as f32]],
                h1: left[i],
                h2: right[i],
                fixed: false,
            }
        }));
        let mut bz = std::mem::take(&mut w.bez);
        for b in bz.iter_mut() {
            correct_stored(b);
        }
        if n >= 2 {
            recalc(&mut bz, smoothing, ends, w);
        }
        for (h, b) in handles.iter_mut().zip(&bz) {
            *h = [b.v[0][0] as f64, b.v[0][1] as f64, b.v[2][0] as f64, b.v[2][1] as f64];
        }
        w.bez = bz;
    });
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


/// A key as Blender holds it: left handle, key, right handle (frame, value), in 32-bit floats.
#[derive(Clone, Copy, Debug)]
struct Bez {
    v: [[f32; 2]; 3],
    h1: HandleType,
    h2: HandleType,
    /// Blender's `auto_handle_type` other than normal: the first pass fixed the key's automatic handles (flat at an
    /// extreme or at a CONSTANT end), so the smoothing pass leaves them and solves around them.
    fixed: bool,
}

impl Bez {
    /// Both handles automatic (`BEZT_IS_AUTOH`).
    fn auto(&self) -> bool {
        self.h1.is_auto() && self.h2.is_auto()
    }

    /// A key the smoothing pass may change.
    fn free_auto(&self) -> bool {
        self.auto() && !self.fixed
    }
}

/// The buffers of one thread, reused from curve to curve.
#[derive(Default)]
struct Work {
    bez: Vec<Bez>,
    dx: Vec<f32>,
    dy: Vec<f32>,
    l: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    d: Vec<f32>,
    h: Vec<f32>,
    hmax: Vec<f32>,
    hmin: Vec<f32>,
    eq0: Vec<[f32; 4]>,
    locked: Vec<bool>,
    unlocks: Vec<u8>,
    tmp: Vec<f32>,
    b2: Vec<f32>,
    cd: Vec<(f64, f64)>,
}

thread_local! {
    static WORK: RefCell<Work> = RefCell::new(Work::default());
}

fn refill<T: Clone>(v: &mut Vec<T>, n: usize, x: T) {
    v.clear();
    v.resize(n, x);
}

/// Blender's `sort_time_fcurve` on a sorted key: a stored pair on the wrong sides of its key swapped; one on the wrong
/// side moved onto the key's frame.
fn correct_stored(b: &mut Bez) {
    let x = b.v[1][0];
    if b.v[0][0] > x && b.v[2][0] < x {
        b.v.swap(0, 2);
    } else {
        if b.v[0][0] > x {
            b.v[0][0] = x;
        }
        if b.v[2][0] < x {
            b.v[2][0] = x;
        }
    }
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// `a + b·f`, as Blender's `madd_v3_v3v3fl` (no fused multiply-add).
fn madd(a: [f32; 2], b: [f32; 2], f: f32) -> [f32; 2] {
    [a[0] + b[0] * f, a[1] + b[1] * f]
}

/// `len_v3v3` of two points of an F-curve (their third coordinate is 0).
fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    let d = sub(b, a);
    (d[0] * d[0] + d[1] * d[1]).sqrt()
}

/// `BKE_fcurve_handles_recalc_ex` on two keys or more, the stored handles corrected.
fn recalc(bz: &mut [Bez], smoothing: Smoothing, ends: Ends, w: &mut Work) {
    let n = bz.len();
    // Cyclic only when both end keys have both handles automatic.
    let cycle = ends.cyclic && bz[0].auto() && bz[n - 1].auto();
    let smooth = smoothing != Smoothing::None;
    let (first, last) = (bz[0].v[1], bz[n - 1].v[1]);
    // Across a cycle: the second-to-last key moved back by a cycle, the second moved on by one.
    let before_first = add(bz[n - 2].v[1], sub(first, last));
    let after_last = add(bz[1].v[1], sub(last, first));
    for i in 0..n {
        // Each key reads only its neighbours' key points, which this pass does not change.
        let prev = if i > 0 { Some(bz[i - 1].v[1]) } else { cycle.then_some(before_first) };
        let next = if i + 1 < n { Some(bz[i + 1].v[1]) } else { cycle.then_some(after_last) };
        let b = &mut bz[i];
        let x = b.v[1][0];
        if b.v[0][0] > x {
            b.v[0][0] = x;
        }
        if b.v[2][0] < x {
            b.v[2][0] = x;
        }
        calc_handle(b, prev, next, smooth);
        if b.auto() && !cycle && (i == 0 || i == n - 1) && !ends.linear {
            b.v[0][1] = b.v[1][1];
            b.v[2][1] = b.v[1][1];
            b.fixed = true;
        }
    }
    if cycle && (bz[0].fixed || bz[n - 1].fixed) {
        for i in [0, n - 1] {
            let b = &mut bz[i];
            b.v[0][1] = b.v[1][1];
            b.v[2][1] = b.v[1][1];
            b.fixed = true;
        }
    }
    if smooth {
        smooth_fcurve(bz, cycle, w);
    }
}

/// `calchandleNurb_intern` for an F-curve key: `prev` and `next` its neighbours' key points (`None` past an end).
fn calc_handle(b: &mut Bez, prev: Option<[f32; 2]>, next: Option<[f32; 2]>, smooth: bool) {
    use HandleType::*;
    b.fixed = false;
    if b.h1 == Free && b.h2 == Free {
        return;
    }
    let p2 = b.v[1];
    let mirror = |o: [f32; 2]| [2.0 * p2[0] - o[0], 2.0 * p2[1] - o[1]];
    let p1 = match prev {
        Some(p) => p,
        None => mirror(next.expect("a neighbour")),
    };
    let p3 = match next {
        Some(q) => q,
        None => mirror(p1),
    };
    let da = sub(p2, p1);
    let db = sub(p3, p2);
    let (mut len_a, mut len_b) = (da[0], db[0]);
    if len_a == 0.0 {
        len_a = 1.0;
    }
    if len_b == 0.0 {
        len_b = 1.0;
    }
    if b.h1.is_auto() || b.h2.is_auto() {
        let t = [db[0] / len_b + da[0] / len_a, db[1] / len_b + da[1] / len_a];
        let mut len = if smooth { 6.0f32 / 2.5614f32 } else { t[0] };
        len *= 2.5614f32;
        if len != 0.0 {
            let (mut left_hit, mut right_hit) = (false, false);
            if !smooth {
                if len_a > 5.0 * len_b {
                    len_a = 5.0 * len_b;
                }
                if len_b > 5.0 * len_a {
                    len_b = 5.0 * len_a;
                }
            }
            // Neighbours on both sides: an extreme (or a neighbour of the same value) is flat, else a handle stops
            // at its neighbour's value.
            let around = prev.zip(next).map(|(p, q)| (p[1], q[1], p[1] - p2[1], q[1] - p2[1]));
            if b.h1.is_auto() {
                len_a /= len;
                b.v[0] = madd(p2, t, -len_a);
                if let (AutoClamped, Some((py, _, d1, d2))) = (b.h1, around) {
                    if (d1 <= 0.0 && d2 <= 0.0) || (d1 >= 0.0 && d2 >= 0.0) {
                        b.v[0][1] = p2[1];
                        b.fixed = true;
                    } else if (d1 <= 0.0 && py > b.v[0][1]) || (d1 > 0.0 && py < b.v[0][1]) {
                        b.v[0][1] = py;
                        left_hit = true;
                    }
                }
            }
            if b.h2.is_auto() {
                len_b /= len;
                b.v[2] = madd(p2, t, len_b);
                if let (AutoClamped, Some((_, qy, d1, d2))) = (b.h2, around) {
                    if (d1 <= 0.0 && d2 <= 0.0) || (d1 >= 0.0 && d2 >= 0.0) {
                        b.v[2][1] = p2[1];
                        b.fixed = true;
                    } else if (d1 <= 0.0 && qy < b.v[2][1]) || (d1 > 0.0 && qy > b.v[2][1]) {
                        b.v[2][1] = qy;
                        right_hit = true;
                    }
                }
            }
            if left_hit || right_hit {
                // The key's other handle turned onto the stopped handle's line.
                let h1_x = b.v[0][0] - p2[0];
                let h2_x = p2[0] - b.v[2][0];
                if left_hit {
                    b.v[2][1] = p2[1] + ((p2[1] - b.v[0][1]) / h1_x) * h2_x;
                } else {
                    b.v[0][1] = p2[1] + ((p2[1] - b.v[2][1]) / h2_x) * h1_x;
                }
            }
        }
    }
    if b.h1 == Vector {
        b.v[0] = madd(p2, da, -1.0f32 / 3.0f32);
    }
    if b.h2 == Vector {
        b.v[2] = madd(p2, db, 1.0f32 / 3.0f32);
    }
    // Aligning beside a FREE handle, or with none ALIGNED, is skipped.
    if b.h1 == Free || b.h2 == Free || (b.h1 != Aligned && b.h2 != Aligned) {
        return;
    }
    let mut len_a = dist(p2, b.v[0]);
    let mut len_b = dist(p2, b.v[2]);
    if len_a == 0.0 {
        len_a = 1.0;
    }
    if len_b == 0.0 {
        len_b = 1.0;
    }
    let ratio = len_a / len_b;
    const EPS: f32 = 1e-5;
    // The order of a key whose left handle is selected (keys as `keyframe_points.add` and `.insert` make them).
    if b.h2 == Aligned && len_a > EPS {
        let len = 1.0 / ratio;
        b.v[2] = [p2[0] + len * (p2[0] - b.v[0][0]), p2[1] + len * (p2[1] - b.v[0][1])];
    }
    if b.h1 == Aligned && len_b > EPS {
        let len = ratio;
        b.v[0] = [p2[0] + len * (p2[0] - b.v[2][0]), p2[1] + len * (p2[1] - b.v[2][1])];
    }
}

/// `BKE_nurb_handle_smooth_fcurve`: every run of keys free to change, solved between the keys that bound it.
fn smooth_fcurve(bz: &mut [Bez], cyclic: bool, w: &mut Work) {
    let total = bz.len();
    // A cycle with a fixed end key is not solved through.
    let cyclic = cyclic && bz[0].free_auto() && bz[total - 1].free_auto();
    let mut search_base = 0;
    if cyclic {
        if let Some(i) = (1..total - 1).find(|&i| !bz[i].free_auto()) {
            search_base = i;
        } else {
            smooth_run(bz, 0, total, cyclic, w);
            return;
        }
    }
    // Runs closed by a key not free to change; in a cycle they may run across its ends (the last key is the first).
    let (mut start, mut count) = (search_base, 1);
    let mut j = start + 1;
    for _ in 1..total {
        if j == total - 1 && cyclic {
            j = 0;
        }
        if !bz[j].free_auto() {
            smooth_run(bz, start, count + 1, cyclic, w);
            start = j;
            count = 1;
        } else {
            count += 1;
        }
        j += 1;
    }
    if count > 1 {
        smooth_run(bz, start, count, cyclic, w);
    }
}

/// `bezier_clamp`: an AUTO_CLAMPED key's handle height `h[i]` kept from reversing its segment's direction and from
/// passing its neighbour (`dy`: the neighbour's height relative to the key, in the unknown's units).
fn clamp(hmax: &mut [f32], hmin: &mut [f32], i: usize, dy: f32, clamped: bool) {
    if !clamped {
        return;
    }
    if dy > 0.0 {
        hmax[i] = if hmax[i] < dy { hmax[i] } else { dy };
        hmin[i] = 0.0;
    } else if dy < 0.0 {
        hmax[i] = 0.0;
        hmin[i] = if hmin[i] > dy { hmin[i] } else { dy };
    } else {
        hmax[i] = 0.0;
        hmin[i] = 0.0;
    }
}

/// `bezier_check_solve_end_handle`: whether a run's end key's inner handle is solved (VECTOR, or automatic at the
/// curve's end and not fixed) rather than held.
fn solves_end(b: &Bez, t: HandleType, end: bool) -> bool {
    t == HandleType::Vector || (end && t.is_auto() && !b.fixed)
}

/// `bezier_calc_handle_adj`: a held handle offset `hsize` (frame, height) scaled to fit its gap `dx`; returns how far
/// its frame is from a third of the gap, as the equations need it.
fn handle_adj(hsize: &mut [f32; 2], dx: f32) -> f32 {
    let fac = dx / (hsize[0] + dx / 3.0);
    if fac < 1.0 {
        hsize[0] *= fac;
        hsize[1] *= fac;
    }
    1.0 - 3.0 * hsize[0] / dx
}

/// `bezier_handle_calc_smooth_fcurve`: the run of `count` keys from `start` (across a cycle's ends when `cycle`).
/// The unknown `h[i]` is key i's right handle height above it; its left one is `-h[i] / l[i]`.
fn smooth_run(bz: &mut [Bez], start: usize, count: usize, cycle: bool, w: &mut Work) {
    use HandleType::*;
    if count < 2 {
        return;
    }
    let total = bz.len();
    let full_cycle = start == 0 && count == total && cycle;
    let first = start;
    let last = if start + count > total { start + count - total } else { start + count - 1 };
    let mut solve_first = solves_end(&bz[first], bz[first].h2, start == 0);
    let mut solve_last = solves_end(&bz[last], bz[last].h1, start + count == total);
    if count == 2 && !full_cycle && solve_first == solve_last {
        return;
    }
    let Work { dx, dy, l, a, b, c, d, h, hmax, hmin, .. } = w;
    for v in [&mut *dx, &mut *dy, &mut *l, &mut *a, &mut *b, &mut *c, &mut *d, &mut *h] {
        refill(v, count, 0.0);
    }
    refill(hmax, count, f32::MAX);
    refill(hmin, count, -f32::MAX);
    dx[0] = f32::NAN;
    dy[0] = f32::NAN;
    let mut j = start + 1;
    for i in 1..count {
        dx[i] = bz[j].v[1][0] - bz[j - 1].v[1][0];
        dy[i] = bz[j].v[1][1] - bz[j - 1].v[1][1];
        if cycle && j == total - 1 {
            j = 0;
        }
        j += 1;
    }
    // Ratios of the frame gaps.
    if full_cycle {
        dx[0] = dx[count - 1];
        dy[0] = dy[count - 1];
        l[0] = dx[1] / dx[0];
        l[count - 1] = l[0];
    } else {
        l[0] = 1.0;
        l[count - 1] = 1.0;
    }
    for i in 1..count - 1 {
        l[i] = dx[i + 1] / dx[i];
    }
    // Bounds of the AUTO_CLAMPED keys' heights.
    let clamped = |b: &Bez| b.h1 == AutoClamped || b.h2 == AutoClamped;
    let mut clamped_cur = clamped(&bz[first]);
    let mut j = start + 1;
    for i in 1..count {
        let clamped_prev = clamped_cur;
        clamped_cur = clamped(&bz[j]);
        if cycle && j == total - 1 {
            j = 0;
            clamped_cur = clamped_cur || clamped(&bz[0]);
        }
        clamp(hmax, hmin, i - 1, dy[i], clamped_prev);
        clamp(hmax, hmin, i, dy[i] * l[i], clamped_cur);
        j += 1;
    }
    let eq_continuous = |a: &mut [f32], b: &mut [f32], c: &mut [f32], d: &mut [f32], i: usize| {
        a[i] = l[i] * l[i];
        b[i] = 2.0 * (l[i] + 1.0);
        c[i] = 1.0 / l[i + 1];
        d[i] = dy[i] * l[i] * l[i] + dy[i + 1];
    };
    let (mut first_adj, mut last_adj) = (0.0f32, 0.0f32);
    let mut solve_count = count;
    if full_cycle {
        // The last key is the first: one unknown fewer.
        solve_count = count - 1;
        let i = solve_count;
        hmin[0] = if hmin[0] > hmin[i] { hmin[0] } else { hmin[i] };
        hmax[0] = if hmax[0] < hmax[i] { hmax[0] } else { hmax[i] };
        solve_first = true;
        solve_last = true;
        eq_continuous(a, b, c, d, 0);
    } else {
        // Ends: a held handle, or no acceleration.
        if !solve_first {
            let mut t = sub(bz[first].v[2], bz[first].v[1]);
            first_adj = handle_adj(&mut t, dx[1]);
            lock(a, b, c, d, 0, t[1]);
        } else {
            a[0] = 0.0;
            b[0] = 2.0;
            c[0] = 1.0 / l[1];
            d[0] = dy[1];
        }
        if !solve_last {
            let mut t = sub(bz[last].v[1], bz[last].v[0]);
            last_adj = handle_adj(&mut t, dx[count - 1]);
            lock(a, b, c, d, count - 1, t[1]);
        } else {
            let i = count - 1;
            a[i] = l[i] * l[i];
            b[i] = 2.0 * l[i];
            c[i] = 0.0;
            d[i] = dy[i] * l[i] * l[i];
        }
    }
    for i in 1..count - 1 {
        eq_continuous(a, b, c, d, i);
    }
    // A held handle whose frame is not a third of its gap.
    if !full_cycle {
        if count > 2 || solve_last {
            b[1] += l[1] * first_adj;
        }
        if count > 2 || solve_first {
            b[count - 2] += last_adj;
        }
    }
    if !solve_with_limits(w, solve_count) {
        return;
    }
    let (h, l) = (&mut w.h, &w.l);
    if full_cycle {
        h[count - 1] = h[0];
    }
    let mut j = start + 1;
    for i in 1..count - 1 {
        let end = j == total - 1;
        output_handle(&mut bz[j], false, -h[i] / l[i], end);
        if end {
            j = 0;
        }
        output_handle(&mut bz[j], true, h[i], end);
        j += 1;
    }
    if solve_first {
        output_handle(&mut bz[first], true, h[0], start == 0);
    }
    if solve_last {
        output_handle(&mut bz[last], false, -h[count - 1] / l[count - 1], start + count == total);
    }
}

/// `bezier_lock_unknown`: row i becomes `h[i] = value`.
fn lock(a: &mut [f32], b: &mut [f32], c: &mut [f32], d: &mut [f32], i: usize, value: f32) {
    a[i] = 0.0;
    c[i] = 0.0;
    b[i] = 1.0;
    d[i] = value;
}

/// `bezier_output_handle`: a handle's height set to the key's plus `dy` (AUTO, AUTO_CLAMPED and VECTOR handles only),
/// the key's ALIGNED other handle turned opposite it, or at a curve's end its automatic other handle mirrored.
fn output_handle(b: &mut Bez, right: bool, dy: f32, endpoint: bool) {
    use HandleType::*;
    let idx = if right { 2 } else { 0 };
    let (hr, hm) = if right { (b.h2, b.h1) } else { (b.h1, b.h2) };
    if !matches!(hr, Auto | AutoClamped | Vector) {
        return;
    }
    b.v[idx][1] = b.v[1][1] + dy;
    if hm == Aligned {
        let hlen = dist(b.v[1], b.v[2 - idx]);
        let h2len = dist(b.v[1], b.v[idx]);
        let t = sub(b.v[1], b.v[idx]);
        b.v[2 - idx] = madd(b.v[1], t, hlen / h2len);
    } else if endpoint && matches!(hm, Auto | AutoClamped | Vector) {
        let t = sub(b.v[1], b.v[idx]);
        b.v[2 - idx] = add(b.v[1], t);
    }
}

/// `tridiagonal_solve_with_limits` on the first `n` rows of `w`'s system into `w.h`: solve, hold every height past
/// its bounds at the bound (those held at a nonzero bound first), release a held one whose equation pulls it back
/// inside (twice at most each), until nothing moves. `false` when a solve is not finite.
fn solve_with_limits(w: &mut Work, n: usize) -> bool {
    let Work { a, b, c, d, h, hmax, hmin, eq0, locked, unlocks, tmp, b2, cd, .. } = w;
    eq0.clear();
    eq0.extend((0..n).map(|i| [a[i], b[i], c[i], d[i]]));
    refill(locked, n, false);
    refill(unlocks, n, 0);
    loop {
        if !solve_cyclic(&a[..n], &b[..n], &c[..n], &d[..n], &mut h[..n], tmp, b2, cd) {
            return false;
        }
        let (mut all, mut held) = (false, false);
        let mut overshoot = false;
        let mut released = false;
        loop {
            for i in 0..n {
                if h[i] >= hmin[i] && h[i] <= hmax[i] {
                    continue;
                }
                overshoot = true;
                let target = if h[i] > hmax[i] { hmax[i] } else { hmin[i] };
                if target != 0.0 || all {
                    locked[i] = true;
                    lock(a, b, c, d, i, target);
                    held = true;
                }
            }
            all = true;
            // Again with every bound when heights overshot only toward 0.
            if !overshoot || held {
                break;
            }
        }
        if !held {
            for i in 0..n {
                if !locked[i] || unlocks[i] >= 2 {
                    continue;
                }
                // The direction the original equation pulls the height in (only its sign counts).
                let [a0, b0, c0, d0] = eq0[i];
                let state = a0 * h[(i + n - 1) % n] + b0 * h[i] + c0 * h[(i + 1) % n] - d0;
                let relax = -state * b0;
                if (relax > 0.0 && h[i] < hmax[i]) || (relax < 0.0 && h[i] > hmin[i]) {
                    [a[i], b[i], c[i], d[i]] = eq0[i];
                    locked[i] = false;
                    unlocks[i] += 1;
                    released = true;
                }
            }
        }
        if !(overshoot || released) {
            return true;
        }
    }
}

/// `BLI_tridiagonal_solve_cyclic`: row i is `a[i]·x[i-1] + b[i]·x[i] + c[i]·x[i+1] = d[i]`, indices mod n.
#[allow(clippy::too_many_arguments)]
fn solve_cyclic(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    d: &[f32],
    x: &mut [f32],
    tmp: &mut Vec<f32>,
    b2: &mut Vec<f32>,
    cd: &mut Vec<(f64, f64)>,
) -> bool {
    let n = x.len();
    if n == 1 {
        x[0] = d[0] / (a[0] + b[0] + c[0]);
        return x[0].is_finite();
    }
    if n == 2 {
        let a2 = [0.0, a[1] + c[1]];
        let c2 = [a[0] + c[0], 0.0];
        x.copy_from_slice(d);
        return solve_tri(&a2, b, &c2, x, cd);
    }
    let (a0, cn) = (a[0], c[n - 1]);
    if a0 == 0.0 && cn == 0.0 {
        x.copy_from_slice(d);
        return solve_tri(a, b, c, x, cd);
    }
    // The cyclic terms taken out as a correction (Sherman–Morrison).
    b2.clear();
    b2.extend_from_slice(b);
    b2[0] -= a0;
    b2[n - 1] -= cn;
    refill(tmp, n, 0.0);
    tmp[0] = a0;
    tmp[n - 1] = cn;
    if !solve_tri(a, b2, c, tmp, cd) {
        return false;
    }
    x.copy_from_slice(d);
    if !solve_tri(a, b2, c, x, cd) {
        return false;
    }
    let coeff = (x[0] + x[n - 1]) / (1.0 + tmp[0] + tmp[n - 1]);
    for i in 0..n {
        x[i] -= coeff * tmp[i];
    }
    true
}

/// `BLI_tridiagonal_solve` (`a[0]` and `c[n-1]` ignored), in place: `x` holds the right-hand side and receives the
/// solution. The sweep runs in 64 bits from the 32-bit coefficients, the result is stored in 32. `false` when the
/// first unknown is not finite.
fn solve_tri(a: &[f32], b: &[f32], c: &[f32], x: &mut [f32], cd: &mut Vec<(f64, f64)>) -> bool {
    let n = x.len();
    cd.clear();
    let mut cp = c[0] as f64 / b[0] as f64;
    let mut dp = x[0] as f64 / b[0] as f64;
    cd.push((cp, dp));
    for i in 1..n {
        let den = b[i] as f64 - a[i] as f64 * cp;
        cp = c[i] as f64 / den;
        dp = (x[i] as f64 - a[i] as f64 * dp) / den;
        cd.push((cp, dp));
    }
    let mut xp = dp;
    x[n - 1] = xp as f32;
    for i in (0..n - 1).rev() {
        xp = cd[i].1 - cd[i].0 * xp;
        x[i] = xp as f32;
    }
    xp.is_finite()
}
