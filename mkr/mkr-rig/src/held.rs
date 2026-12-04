//! The stepped stage's holds: a curve's keys rewritten so it holds its value on each step of a window, as
//! `mkmmd/blender/build/stepped.py` keys them (`hold_all`, `hold`, `_held`, `_moved`, `_write`; the windows from
//! `mkmmd/core/stepped.py`).
//!
//! The rule (mk's Python; `tests/blender/held_cases.py` runs it in Blender 4.2 on synthetic curves):
//! - A window is its steps (frames, increasing) and its end `to` (the first frame it does not hold). It writes a key
//!   half a frame before each step holding the curve's value AT the step, and a closing key at `to - 0.5` holding the
//!   curve's value there. The window's keys are CONSTANT but the closing one, which takes the interpolation of the last
//!   old key at or before it (within 1e-6; LINEAR when there is none): the curve takes up its own course from there.
//!   They are written with both handles at the key, AUTO_CLAMPED, easing AUTO.
//! - The old keys from 1e-6 before the window's first key to 1e-6 after its closing key are dropped; the others keep
//!   their frames, values, interpolation, easing, handles and handle types.
//! - Several windows on one curve, in their order: a curve with no BEZIER key reads every window's values off the
//!   curve as it was and is written once (`hold_all`'s fast path), unless a window reads (a step or its closing frame)
//!   within an earlier window's moved span (`_moved`: from the old key before that window's first key to the key after
//!   its closing one, half-open); then, and for a curve with a BEZIER key, the windows are held one after another, each
//!   reading the curve as the one before wrote it.
//! - A curve without keys, or with no window, is left as it is. A curve with modifiers is the caller's to leave and
//!   count (the stage does). An NLA strip is held through its clock ([`clock`]: `_clock`'s keys, its frame range to
//!   its action range, linear), in the windows that overlap the strip; a strap's point cache likewise
//!   (`_strap_clocks`).
//!
//! What Blender's `FCurve.update` does after each write (`_write`) is `handles`' (the one call site: `after_write`):
//! the keys as `handles::normalise_keys` leaves them (sorted, near keys merged), their handles
//! `handles::recalc_handles`'s for the curve's extrapolation and auto smoothing.
//!
//! Where ours differs from Blender: the values read off the curve are `fcurve`'s (64-bit; within 3.4e-6 of the value
//! range of Blender's own), stored as 32-bit floats; the handles are `handles`' (its own differences). Key counts,
//! frames, interpolation, handle types and easing follow mk's Python and `handles::normalise_keys` exactly.
//!
//! A curve the scene file keeps without handle rows (no key neither constant nor linear) is taken with AUTO_CLAMPED
//! handle types and its handles at its keys; they shape nothing such a curve reads.
//! Not implemented (an `Err`): an easing interpolation (`fcurve` has none) on a curve a window reads, a window whose
//! steps are not increasing or reach its end, keys not sorted by frame, a code outside the scene file's tables, and
//! what `handles::recalc_handles` refuses (CONT_ACCEL with handle types not all AUTO_CLAMPED or all AUTO).

use anyhow::{bail, ensure, Context, Result};
use rayon::prelude::*;

use crate::fcurve::{self, Curve, Extrapolation, Interpolation, ValueKind};
use crate::handles::{self, Ends, HandleType, Smoothing};

/// Interpolation codes (the scene file's `key_interp`) this module reads and writes.
pub const CONSTANT: u8 = 0;
pub const LINEAR: u8 = 1;
pub const BEZIER: u8 = 2;
/// The handle type of the keys a window adds (`stepped.AUTO_CLAMPED`; the scene file's `key_ext.u8` codes).
pub const AUTO_CLAMPED: u8 = 4;

/// The easings' names by code (3 to 12), for the `Err`s.
const EASINGS: [&str; 10] = ["BACK", "BOUNCE", "CIRC", "CUBIC", "ELASTIC", "EXPO", "QUAD", "QUART", "QUINT", "SINE"];
/// The stage's slack around a window's first and closing keys (`_held`, `_moved`).
const SLACK: f64 = 1e-6;

/// A key as the scene file stores it: 32-bit coordinates, its interpolation (to the next key), handle types (left,
/// right), easing, and its easings' back, amplitude and period (`key_frame`, `key_value`, `key_interp`,
/// `key_ext.f32`, `key_ext.u8`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KeyRow {
    /// `[frame, value]`.
    pub co: [f32; 2],
    pub left: [f32; 2],
    pub right: [f32; 2],
    pub interp: u8,
    pub handle_types: [u8; 2],
    pub easing: u8,
    pub back: f32,
    pub amplitude: f32,
    pub period: f32,
}

impl KeyRow {
    /// A key as the stage writes one: both handles at it, AUTO_CLAMPED, easing AUTO.
    pub fn new(co: [f32; 2], interp: u8) -> Self {
        Self { co, left: co, right: co, interp, handle_types: [AUTO_CLAMPED; 2], ..Self::default() }
    }
}

/// One curve's keys as the scene file holds them (`scene::CurveKeys`' slices): `ext` the handle rows
/// (`[left x, left y, right x, right y, back, amplitude, period]`, `[left type, right type, easing]`), `None` for a
/// curve stored without them.
#[derive(Clone, Copy, Debug)]
pub struct Keys<'a> {
    pub frame: &'a [f32],
    pub value: &'a [f32],
    pub interp: &'a [u8],
    pub ext: Option<(&'a [[f32; 7]], &'a [[u8; 3]])>,
}

impl Keys<'_> {
    pub fn len(&self) -> usize {
        self.frame.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frame.is_empty()
    }
}

/// Where held keys go: the scene file's columns, every key with its handle rows.
#[derive(Debug)]
pub struct KeysMut<'a> {
    pub frame: &'a mut [f32],
    pub value: &'a mut [f32],
    pub interp: &'a mut [u8],
    pub ext_f32: &'a mut [[f32; 7]],
    pub ext_u8: &'a mut [[u8; 3]],
}

impl<'a> KeysMut<'a> {
    pub fn len(&self) -> usize {
        self.frame.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frame.is_empty()
    }

    /// The first `n` keys and the rest.
    pub fn split_at(self, n: usize) -> (KeysMut<'a>, KeysMut<'a>) {
        let (f0, f1) = self.frame.split_at_mut(n);
        let (v0, v1) = self.value.split_at_mut(n);
        let (i0, i1) = self.interp.split_at_mut(n);
        let (e0, e1) = self.ext_f32.split_at_mut(n);
        let (u0, u1) = self.ext_u8.split_at_mut(n);
        (
            KeysMut { frame: f0, value: v0, interp: i0, ext_f32: e0, ext_u8: u0 },
            KeysMut { frame: f1, value: v1, interp: i1, ext_f32: e1, ext_u8: u1 },
        )
    }

    /// `rows` into the columns (as long).
    pub fn write(&mut self, rows: &[KeyRow]) {
        assert_eq!(rows.len(), self.len(), "held: {} keys into {} rows", rows.len(), self.len());
        for (i, k) in rows.iter().enumerate() {
            self.frame[i] = k.co[0];
            self.value[i] = k.co[1];
            self.interp[i] = k.interp;
            self.ext_f32[i] = [k.left[0], k.left[1], k.right[0], k.right[1], k.back, k.amplitude, k.period];
            self.ext_u8[i] = [k.handle_types[0], k.handle_types[1], k.easing];
        }
    }
}

/// A window of a stepped entry (`mkmmd.core.stepped.normalize`): the frames a new pose is drawn on (increasing) and
/// the first frame it no longer holds (`to`).
#[derive(Clone, Copy, Debug)]
pub struct Window<'a> {
    pub steps: &'a [f64],
    pub to: f64,
}

impl Window<'_> {
    fn check(&self) -> Result<()> {
        let Some(&last) = self.steps.last() else { bail!("held: a window without steps (to {})", self.to) };
        ensure!(
            self.steps.iter().all(|s| s.is_finite()) && self.steps.windows(2).all(|w| w[0] < w[1]),
            "held: a window's steps are not increasing ({:?})",
            self.steps
        );
        ensure!(self.to - 0.5 > last, "held: a window's end {} is not after its last step {last}", self.to);
        Ok(())
    }
}

/// What of a curve besides its keys the holds read: its extrapolation and rounding flags (its values), its auto
/// smoothing (its handles; CONT_ACCEL on every curve the build makes).
#[derive(Clone, Copy, Debug)]
pub struct Setting {
    pub extrapolation: Extrapolation,
    pub kind: ValueKind,
    pub smoothing: Smoothing,
}

/// Reused buffers for [`hold`] and [`held_len`]: one per thread, nothing allocated per key once warm.
#[derive(Debug, Default)]
pub struct Scratch {
    cur: Vec<KeyRow>,
    work: Vec<KeyRow>,
    spare: Vec<KeyRow>,
    at: Vec<f64>,
    values: Vec<f64>,
    spans: Vec<(f64, f64)>,
    update: Update,
}

/// Buffers for `handles`' calls.
#[derive(Debug, Default)]
struct Update {
    rows: Vec<KeyRow>,
    frames: Vec<f64>,
    values: Vec<f64>,
    left: Vec<HandleType>,
    right: Vec<HandleType>,
    handles: Vec<[f64; 4]>,
}

/// The curve's keys once `windows` (in their order) are held (`hold_all`). The keys are in `scratch` until its
/// next use.
pub fn hold<'s>(keys: Keys, setting: Setting, windows: &[Window], scratch: &'s mut Scratch) -> Result<&'s [KeyRow]> {
    run(keys, Some(&setting), windows, scratch)?;
    Ok(&scratch.cur)
}

/// How many keys [`hold`] gives (its frames only: no value, handle row or handle is read).
pub fn held_len(keys: Keys, windows: &[Window], scratch: &mut Scratch) -> Result<usize> {
    run(Keys { ext: None, ..keys }, None, windows, scratch)?;
    Ok(scratch.cur.len())
}

/// One curve of a batch: its keys, settings, and the windows it steps in (in time order).
#[derive(Clone, Copy, Debug)]
pub struct HoldCurve<'a> {
    pub keys: Keys<'a>,
    pub setting: Setting,
    pub windows: &'a [Window<'a>],
}

/// The batch's first pass, in parallel: each curve's number of held keys (for the caller's buffers).
pub fn held_counts(curves: &[HoldCurve]) -> Result<Vec<usize>> {
    curves
        .par_iter()
        .enumerate()
        .map_init(Scratch::default, |s, (i, c)| held_len(c.keys, c.windows, s).with_context(|| format!("held: curve {i}")))
        .collect()
}

/// The batch's second pass, in parallel: every curve's held keys into `out`, curve `i`'s `counts[i]` keys after the
/// curves before it ([`held_counts`]).
pub fn hold_batch(curves: &[HoldCurve], counts: &[usize], out: KeysMut) -> Result<()> {
    ensure!(counts.len() == curves.len(), "held: {} counts for {} curves", counts.len(), curves.len());
    let total: usize = counts.iter().sum();
    ensure!(
        out.len() == total
            && out.value.len() == total
            && out.interp.len() == total
            && out.ext_f32.len() == total
            && out.ext_u8.len() == total,
        "held: buffers of {} keys for {total} held keys",
        out.len()
    );
    let mut parts = Vec::with_capacity(curves.len());
    let mut rest = out;
    for &n in counts {
        let (part, tail) = rest.split_at(n);
        parts.push(part);
        rest = tail;
    }
    parts.into_par_iter().zip(curves.par_iter()).enumerate().try_for_each_init(
        Scratch::default,
        |s, (i, (mut part, c))| -> Result<()> {
            let rows = hold(c.keys, c.setting, c.windows, s).with_context(|| format!("held: curve {i}"))?;
            ensure!(rows.len() == part.len(), "held: curve {i}: {} keys held, {} counted", rows.len(), part.len());
            part.write(rows);
            Ok(())
        },
    )
}

/// The keys `_clock` writes on an NLA strip (Animated Strip Time) and `_strap_clocks` on a strap's point cache: from
/// `start` (`[frame, time]`) linearly to `end`, with the handles Blender's update gives them on a new curve of
/// constant extrapolation and auto smoothing `smoothing`.
pub fn clock(start: [f32; 2], end: [f32; 2], smoothing: Smoothing) -> Result<[KeyRow; 2]> {
    let mut keys = vec![KeyRow::new(start, LINEAR), KeyRow::new(end, LINEAR)];
    let setting = Setting { extrapolation: Extrapolation::Constant, kind: ValueKind::default(), smoothing };
    after_write(&mut keys, Some(&setting), &mut Update::default())?;
    ensure!(keys.len() == 2, "held: a clock from {start:?} to {end:?} is one key to Blender");
    Ok([keys[0], keys[1]])
}

fn run(keys: Keys, setting: Option<&Setting>, windows: &[Window], s: &mut Scratch) -> Result<()> {
    read_rows(keys, &mut s.cur)?;
    for w in windows {
        w.check()?;
    }
    if s.cur.is_empty() || windows.is_empty() {
        return Ok(());
    }
    // `hold_all`'s fast path: a curve without Bezier segments, read once and written once.
    if windows.len() > 1 && !s.cur.iter().any(|k| k.interp == BEZIER) {
        // The windows' keys are written into `work` with the original keys after them taken from `cur[p..]` as
        // they are reached, not copied for every window ([`View`]); `flat` once that order is lost.
        s.work.clear();
        let mut p = 0;
        let mut flat = false;
        s.spans.clear();
        let mut original: Option<Curve> = None;
        let mut fast = true;
        for w in windows {
            reading_frames(w, &mut s.at);
            if s.at.iter().any(|&t| s.spans.iter().any(|&(lo, hi)| lo <= t && t < hi)) {
                fast = false;
                break;
            }
            match setting {
                Some(st) => {
                    if original.is_none() {
                        original = Some(eval_curve(&s.cur, st)?);
                    }
                    s.values.resize(s.at.len(), 0.0);
                    original.as_ref().unwrap().sample(&s.at, &mut s.values);
                }
                None => fill_zero(&mut s.values, s.at.len()),
            }
            if !flat {
                flat = !held_view(&mut s.work, &s.cur, &mut p, w, &s.values);
                if flat {
                    s.work.extend_from_slice(&s.cur[p..]);
                    p = s.cur.len();
                }
            }
            if flat {
                held(&mut s.work, &mut s.spare, w, &s.values);
                s.spans.push(moved(&s.work, w));
            } else {
                s.spans.push(View { out: &s.work, rest: &s.cur[p..] }.moved(w));
            }
        }
        if fast {
            s.work.extend_from_slice(&s.cur[p..]);
            std::mem::swap(&mut s.cur, &mut s.work);
            after_write(&mut s.cur, setting, &mut s.update)?;
            return Ok(());
        }
    }
    // One window after another (`hold`), each reading the curve as the one before wrote it.
    for w in windows {
        reading_frames(w, &mut s.at);
        match setting {
            Some(st) => {
                s.values.resize(s.at.len(), 0.0);
                eval_curve(&s.cur, st)?.sample(&s.at, &mut s.values);
            }
            None => fill_zero(&mut s.values, s.at.len()),
        }
        held(&mut s.cur, &mut s.spare, w, &s.values);
        after_write(&mut s.cur, setting, &mut s.update)?;
    }
    Ok(())
}

/// What Blender does to the keys `_write` writes (`FCurve.update`): every key's back, amplitude and period 0 (the cases:
/// the stage writes none of them to the keys it re-creates); the keys as `handles::normalise_keys` leaves them (a merged
/// key's stored handles moved with it); their handles `handles::recalc_handles`'s. Counting (`setting` `None`): the
/// keys only.
fn after_write(keys: &mut Vec<KeyRow>, setting: Option<&Setting>, u: &mut Update) -> Result<()> {
    for k in keys.iter_mut() {
        k.back = 0.0;
        k.amplitude = 0.0;
        k.period = 0.0;
    }
    u.frames.clear();
    u.frames.extend(keys.iter().map(|k| k.co[0] as f64));
    // Keys in order and at least the merge gap apart are left as they are: no call needed.
    let plain = u.frames.iter().all(|f| f.is_finite())
        && u.frames.windows(2).all(|w| w[1] - w[0] >= handles::MERGE_GAP);
    let kept = if plain { Vec::new() } else { handles::normalise_keys(&u.frames)? };
    if !plain && (kept.len() != keys.len() || kept.iter().enumerate().any(|(i, k)| k.from != i || k.frame != u.frames[i])) {
        u.rows.clear();
        for k in &kept {
            let mut r = keys[k.from];
            let d = k.frame - u.frames[k.from];
            r.co[0] = k.frame as f32;
            r.left[0] = (r.left[0] as f64 + d) as f32;
            r.right[0] = (r.right[0] as f64 + d) as f32;
            u.rows.push(r);
        }
        std::mem::swap(keys, &mut u.rows);
    }
    let Some(st) = setting else { return Ok(()) };
    let ends = match st.extrapolation {
        Extrapolation::Constant => Ends::CONSTANT,
        Extrapolation::Linear => Ends::LINEAR,
    };
    u.frames.clear();
    u.frames.extend(keys.iter().map(|k| k.co[0] as f64));
    u.values.clear();
    u.values.extend(keys.iter().map(|k| k.co[1] as f64));
    u.left.clear();
    u.right.clear();
    for k in keys.iter() {
        u.left.push(HandleType::from_rna(k.handle_types[0])?);
        u.right.push(HandleType::from_rna(k.handle_types[1])?);
    }
    u.handles.clear();
    u.handles.extend(keys.iter().map(|k| [k.left[0], k.left[1], k.right[0], k.right[1]].map(|x| x as f64)));
    handles::recalc_handles(&u.frames, &u.values, &u.left, &u.right, st.smoothing, ends, &mut u.handles)?;
    for (k, h) in keys.iter_mut().zip(&u.handles) {
        k.left = [h[0] as f32, h[1] as f32];
        k.right = [h[2] as f32, h[3] as f32];
    }
    Ok(())
}

fn fill_zero(v: &mut Vec<f64>, n: usize) {
    v.clear();
    v.resize(n, 0.0);
}

fn read_rows(keys: Keys, out: &mut Vec<KeyRow>) -> Result<()> {
    let n = keys.len();
    ensure!(
        keys.value.len() == n && keys.interp.len() == n,
        "held: {n} key frames, {} values, {} interpolations",
        keys.value.len(),
        keys.interp.len()
    );
    out.clear();
    match keys.ext {
        Some((f, u)) => {
            ensure!(f.len() == n && u.len() == n, "held: {n} keys, {} and {} handle rows", f.len(), u.len());
            out.extend((0..n).map(|i| KeyRow {
                co: [keys.frame[i], keys.value[i]],
                left: [f[i][0], f[i][1]],
                right: [f[i][2], f[i][3]],
                interp: keys.interp[i],
                handle_types: [u[i][0], u[i][1]],
                easing: u[i][2],
                back: f[i][4],
                amplitude: f[i][5],
                period: f[i][6],
            }));
        }
        None => out.extend((0..n).map(|i| KeyRow::new([keys.frame[i], keys.value[i]], keys.interp[i]))),
    }
    for (i, k) in out.iter().enumerate() {
        ensure!(k.co[0].is_finite(), "held: key {i} at frame {}", k.co[0]);
        ensure!(k.interp <= 12, "held: key {i}: unknown interpolation code {}", k.interp);
        ensure!(
            k.handle_types[0] <= 4 && k.handle_types[1] <= 4,
            "held: key {i}: unknown handle type codes {:?}",
            k.handle_types
        );
        ensure!(k.easing <= 3, "held: key {i}: unknown easing code {}", k.easing);
        if i > 0 && out[i - 1].co[0] > k.co[0] {
            bail!("held: keys not sorted by frame (key {} at {}, then {})", i - 1, out[i - 1].co[0], k.co[0]);
        }
    }
    Ok(())
}

/// The curve as `fcurve` evaluates it.
fn eval_curve(rows: &[KeyRow], st: &Setting) -> Result<Curve> {
    let mut keys = Vec::with_capacity(rows.len());
    for (i, k) in rows.iter().enumerate() {
        let interpolation = match k.interp {
            CONSTANT => Interpolation::Constant,
            LINEAR => Interpolation::Linear,
            BEZIER => Interpolation::Bezier,
            c => bail!(
                "held: key {i} at frame {}: interpolation {} (an easing) is not implemented",
                k.co[0],
                EASINGS[(c - 3) as usize]
            ),
        };
        let f = |p: [f32; 2]| [p[0] as f64, p[1] as f64];
        keys.push(fcurve::Key {
            frame: k.co[0] as f64,
            value: k.co[1] as f64,
            left: f(k.left),
            right: f(k.right),
            interpolation,
        });
    }
    Curve::new(keys, st.extrapolation, st.kind, &[])
}

/// The frames window `w` reads its values at: each step, then its closing frame.
fn reading_frames(w: &Window, at: &mut Vec<f64>) {
    at.clear();
    at.extend_from_slice(w.steps);
    at.push(w.to - 0.5);
}

/// `_held`: the keys with window `w` held at `values` (each step's, then the closing frame's).
fn held(cur: &mut Vec<KeyRow>, spare: &mut Vec<KeyRow>, w: &Window, values: &[f64]) {
    let first = w.steps[0] - 0.5;
    let close = w.to - 0.5;
    let a = cur.partition_point(|k| (k.co[0] as f64) < first - SLACK);
    let b = cur.partition_point(|k| (k.co[0] as f64) <= close + SLACK);
    let tail = if b > 0 { cur[b - 1].interp } else { LINEAR };
    let n = w.steps.len();
    spare.clear();
    spare.extend_from_slice(&cur[..a]);
    for (i, &v) in values.iter().enumerate() {
        let frame = if i < n { w.steps[i] - 0.5 } else { close };
        spare.push(KeyRow::new([frame as f32, v as f32], if i < n { CONSTANT } else { tail }));
    }
    spare.extend_from_slice(&cur[b..]);
    std::mem::swap(cur, spare);
}

/// The fast path's curve while its windows are written: `out`, then `rest` (original keys not reached yet). Kept
/// sorted by frame as a whole, so a search of the whole is a search of one part: the same index `partition_point`
/// gives on the two joined.
struct View<'a> {
    out: &'a [KeyRow],
    rest: &'a [KeyRow],
}

impl View<'_> {
    fn part(&self, pred: impl Fn(&KeyRow) -> bool) -> usize {
        match self.out.last() {
            Some(k) if !pred(k) => self.out.partition_point(pred),
            _ => self.out.len() + self.rest.partition_point(pred),
        }
    }

    fn get(&self, i: usize) -> &KeyRow {
        if i < self.out.len() {
            &self.out[i]
        } else {
            &self.rest[i - self.out.len()]
        }
    }

    fn len(&self) -> usize {
        self.out.len() + self.rest.len()
    }

    /// [`moved`] on the two joined.
    fn moved(&self, w: &Window) -> (f64, f64) {
        let x = |i: usize| self.get(i).co[0] as f64;
        let a = self.part(|k| (k.co[0] as f64) < w.steps[0] - 0.5 - SLACK);
        let c = self.part(|k| (k.co[0] as f64) < w.to - 0.5 + SLACK);
        let lo = if a >= 1 { x(a - 1) } else { f64::NEG_INFINITY };
        let hi = if c < self.len() { x(c) } else { f64::INFINITY };
        (lo, hi)
    }
}

/// [`held`] on `out` then `cur[*p..]` (sorted by frame as a whole), the result left the same way. `false`, with
/// nothing changed, when it would not be: a window ending within `out`, or keys out of order once written (the
/// caller joins the two and goes on with [`held`]).
fn held_view(out: &mut Vec<KeyRow>, cur: &[KeyRow], p: &mut usize, w: &Window, values: &[f64]) -> bool {
    let first = w.steps[0] - 0.5;
    let close = w.to - 0.5;
    let n = w.steps.len();
    let frame = |i: usize| if i < n { w.steps[i] - 0.5 } else { close };
    let rest = &cur[*p..];
    let v = View { out, rest };
    let a = v.part(|k| (k.co[0] as f64) < first - SLACK);
    let b = v.part(|k| (k.co[0] as f64) <= close + SLACK);
    let n0 = out.len();
    if b < n0 {
        return false;
    }
    let tail = if b > 0 { v.get(b - 1).interp } else { LINEAR };
    let before = if a >= 1 { Some(v.get(a - 1).co[0]) } else { None };
    let after = rest.get(b - n0).map(|k| k.co[0]);
    let (lo, hi) = (frame(0) as f32, frame(n) as f32);
    if before.is_some_and(|f| f > lo) || after.is_some_and(|f| f < hi) {
        return false;
    }
    if a <= n0 {
        out.truncate(a);
    } else {
        out.extend_from_slice(&rest[..a - n0]);
    }
    for (i, &v) in values.iter().enumerate() {
        out.push(KeyRow::new([frame(i) as f32, v as f32], if i < n { CONSTANT } else { tail }));
    }
    *p += b - n0;
    true
}

/// `_moved`: from the key before window `w`'s first key to the key after its closing one (half-open).
fn moved(cur: &[KeyRow], w: &Window) -> (f64, f64) {
    let x = |i: usize| cur[i].co[0] as f64;
    let a = cur.partition_point(|k| (k.co[0] as f64) < w.steps[0] - 0.5 - SLACK);
    let c = cur.partition_point(|k| (k.co[0] as f64) < w.to - 0.5 + SLACK);
    let lo = if a >= 1 { x(a - 1) } else { f64::NEG_INFINITY };
    let hi = if c < cur.len() { x(c) } else { f64::INFINITY };
    (lo, hi)
}
