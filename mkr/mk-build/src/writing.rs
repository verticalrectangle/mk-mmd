//! Writing: the maths of a hand that writes or draws with a held pen.
//!
//! A pen hand (`grip = "<pen>:<grip>"`) with `strokes` draws marks on a surface of a prop (`use.surface`: a page): each
//! mark is a path in the surface's own coordinates (metres from its centre, `u` along its right, `v` along its `up`)
//! with the times the tip goes down on its first point and comes off its last. Between marks the tip lifts `lift` metres
//! off the surface and travels to the next mark's start; before the first mark it waits lifted over it, after the last
//! it lifts off. A mark with its own `lift` is a move in the air (where the hand goes when it stops writing). The surface
//! may move: the marks ride the prop's root, frame by frame.
//!
//! The hand is split as a hand writes: the forearm and the heel of the hand carry the work (the nib's path low-passed
//! over `follow` seconds, never more than `reach` from the nib), and the wrist and fingers make the small strokes (the
//! pen's frame turned about the wrist joint so the nib lands on its point; the heel slides by what that turn cannot
//! cover). Grade B; grade A for the indices.

use crate::nums::{Table, float, float_or, floats, full, unknown_keys, vec3, vec3_at};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, g};
use serde_json::Value;
use std::f64::consts::PI;

pub const KEYS: [&str; 5] = ["on", "marks", "lift", "follow", "reach"];
pub const MARK_KEYS: [&str; 3] = ["t", "path", "lift"];
/// m: the tip off the paper between marks.
pub const LIFT: f64 = 0.004;
/// s: the forearm's lag behind the nib (the low-pass's sigma).
pub const FOLLOW: f64 = 0.35;
/// m: how far the wrist and fingers carry the nib from where the forearm has put the hand.
pub const REACH: f64 = 0.02;
/// s: the tip comes off (or down) over this at the ends of the first and last marks.
pub const LAND: f64 = 0.06;
/// m: the steadying hand's palm inside the surface's far corner.
pub const STEADY_INSET: f64 = 0.035;

#[derive(Clone, Debug)]
pub struct Mark {
    pub t0: f64,
    pub t1: f64,
    pub path: Vec<DVec2>,
    /// m above the surface: 0 for a drawn mark.
    pub lift: f64,
}

/// A checked `strokes` table, its marks in time order.
#[derive(Clone, Debug)]
pub struct Strokes {
    pub on: String,
    pub marks: Vec<Mark>,
    pub lift: f64,
    pub follow: f64,
    pub reach: f64,
}

/// A `strokes` table checked; an error names what is wrong, `at` what the table is called.
pub fn parse(spec: &Value, at: &str) -> Result<Strokes> {
    let Some(spec) = spec.as_object() else { bail!("{at}: a table {{on, marks, lift, follow, reach}}") };
    if let Some(bad) = unknown_keys(spec, &KEYS).first() {
        bail!("{at}: unknown key {} (have {})", bad.repr(), KEYS.join(", "));
    }
    let Some(on) = spec.get("on").and_then(Value::as_str).filter(|s| s.contains(':')) else {
        bail!("{at}: `on` names the surface the marks are on, \"<prop>:<use.surface>\"");
    };
    let mut marks: Vec<Mark> = Vec::new();
    for (i, m) in full(spec, "marks").and_then(Value::as_array).into_iter().flatten().enumerate() {
        let w = format!("{at}.marks[{i}]");
        let m = m.as_object().ok_or_else(|| anyhow!("{w}: a table {{t, path, lift}}"))?;
        if let Some(bad) = unknown_keys(m, &MARK_KEYS).first() {
            bail!("{w}: unknown key {} (have {})", bad.repr(), MARK_KEYS.join(", "));
        }
        let Some([t0, t1]) = m.get("t").and_then(Value::as_array).map(Vec::as_slice) else {
            bail!("{w}: `t` is [down, up]: clip seconds the tip goes down and comes off");
        };
        let (t0, t1) = (float(t0)?, float(t1)?);
        if t1 < t0 {
            bail!("{w}: comes off at {} s before it goes down at {} s", g(t1), g(t0));
        }
        let point = |p: &Value| match floats(p).ok()?[..] {
            [u, v] if u.is_finite() && v.is_finite() => Some(DVec2::new(u, v)),
            _ => None,
        };
        let path: Option<Vec<DVec2>> =
            m.get("path").and_then(Value::as_array).filter(|p| !p.is_empty()).and_then(|p| p.iter().map(point).collect());
        let Some(path) = path else { bail!("{w}: `path` is [[u, v], ...]: metres on the surface from its centre") };
        if let Some(last) = marks.last().filter(|last| t0 < last.t1 - 1e-9) {
            bail!("{w}: goes down at {} s, before the mark before it comes off ({} s)", g(t0), g(last.t1));
        }
        let lift = float_or(m, "lift", 0.0)?;
        if lift < 0.0 {
            bail!("{w}: `lift` is metres above the surface, not {}", g(lift));
        }
        marks.push(Mark { t0, t1, path, lift });
    }
    if marks.is_empty() {
        bail!("{at}: `marks` is empty: give at least one [{{t = [down, up], path = [[u, v], ...]}}]");
    }
    let number = |k: &str, d: f64| match float_or(spec, k, d)? {
        v if v < 0.0 => Err(anyhow!("{at}: `{k}` is not negative ({})", g(v))),
        v => Ok(v),
    };
    Ok(Strokes {
        on: on.to_owned(),
        marks,
        lift: number("lift", LIFT)?,
        follow: number("follow", FOLLOW)?,
        reach: number("reach", REACH)?,
    })
}

/// A card's `use.surface` in the prop's frame: its centre, its right (`x`: up cross normal), its up (`y`) and its normal.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub center: DVec3,
    pub x: DVec3,
    pub y: DVec3,
    pub normal: DVec3,
}

pub fn surface_axes(entry: &Table) -> Result<Surface> {
    let n = entry.get("normal").map_or(Ok(DVec3::Z), vec3)?.normalize();
    let y = entry.get("up").map_or(Ok(DVec3::Y), vec3)?;
    let y = crate::nums::square(y, n).normalize();
    Ok(Surface { center: vec3_at(entry, "center")?, x: y.cross(n), y, normal: n })
}

/// The mark's index and the first point of a drawn mark (no `lift`) outside a surface of `size` (width, height).
pub fn off_surface(spec: &Strokes, size: DVec2, tol: f64) -> Option<(usize, DVec2)> {
    let half = 0.5 * size + tol;
    spec.marks.iter().enumerate().filter(|(_, m)| m.lift == 0.0).find_map(|(i, m)| {
        m.path.iter().find(|p| p.x.abs() > half.x || p.y.abs() > half.y).map(|&p| (i, p))
    })
}

/// A mark's path with the metres along it at every point.
struct Run<'a> {
    path: &'a [DVec2],
    at: Vec<f64>,
}

impl Run<'_> {
    fn new(path: &[DVec2]) -> Run<'_> {
        let mut run = 0.0;
        let at = (0..path.len())
            .map(|i| {
                if i > 0 {
                    run += path[i].distance(path[i - 1]);
                }
                run
            })
            .collect();
        Run { path, at }
    }

    /// The point a share `s` (0..1) of the way along, by length.
    fn along(&self, s: f64) -> DVec2 {
        let total = self.at[self.at.len() - 1];
        if self.path.len() == 1 || total <= 0.0 {
            return self.path[0];
        }
        let d = s.clamp(0.0, 1.0) * total;
        let k = (np::searchsorted_right(&self.at, d) - 1).min(self.path.len() - 2);
        let seg = self.at[k + 1] - self.at[k];
        let f = if seg > 0.0 { (d - self.at[k]) / seg } else { 0.0 };
        self.path[k] + f * (self.path[k + 1] - self.path[k])
    }
}

/// A stroke's pace: half even, half eased at both ends (a pencil starts and stops a line a little slower).
fn pace(s: f64) -> f64 {
    s - 0.5 * (2.0 * PI * s).sin() / (2.0 * PI)
}

fn smooth(s: f64) -> f64 {
    s * s * (3.0 - 2.0 * s)
}

/// The tip at each of the clip seconds `times`: (u, v, h), h metres above the surface.
pub fn tip_uvh(spec: &Strokes, times: &[f64]) -> Vec<DVec3> {
    let (marks, lift) = (&spec.marks, spec.lift);
    let runs: Vec<Run> = marks.iter().map(|m| Run::new(&m.path)).collect();
    let last = marks.len() - 1;
    times
        .iter()
        .map(|&t| {
            let Some(i) = marks.partition_point(|m| m.t0 <= t).checked_sub(1) else {
                let m = &marks[0]; // waiting over the first mark, coming down at its start
                let s = ((m.t0 - t) / LAND).clamp(0.0, 1.0);
                return m.path[0].extend(if m.lift != 0.0 { m.lift } else { lift.max(m.lift) * smooth(s) });
            };
            let m = &marks[i];
            if t <= m.t1 {
                let s = if m.t1 > m.t0 { (t - m.t0) / (m.t1 - m.t0) } else { 1.0 };
                return runs[i].along(pace(s)).extend(m.lift);
            }
            let end = m.path[m.path.len() - 1];
            if i == last {
                let s = ((t - m.t1) / LAND).min(1.0);
                return end.extend(m.lift + if m.lift != 0.0 { 0.0 } else { lift * smooth(s) });
            }
            let next = &marks[i + 1]; // in the air from this mark's end to the next one's start
            let s = (t - m.t1) / (next.t0 - m.t1);
            let e = smooth(s);
            let base = m.lift + (next.lift - m.lift) * e;
            let h = if m.lift == 0.0 || next.lift == 0.0 {
                let top = lift.max(m.lift).max(next.lift);
                base + (top - base) * (PI * s).sin().max(0.0).sqrt() // up quickly, over, down quickly
            } else {
                base
            };
            (end + (next.path[0] - end) * e).extend(h)
        })
        .collect()
}

/// World points of surface points (u, v, h) on a prop whose root's world matrix is `roots`, one per point: the surface
/// moves with the prop.
pub fn to_world(uvh: &[DVec3], entry: &Surface, roots: &[DMat4]) -> Vec<DVec3> {
    uvh.iter()
        .zip(roots)
        .map(|(p, m)| m.transform_point3(entry.center + p.x * entry.x + p.y * entry.y + p.z * entry.normal))
        .collect()
}

/// `x` low-passed by a Gaussian of `sigma` samples, the ends held.
fn gauss(x: &[DVec3], sigma: f64) -> Vec<DVec3> {
    if sigma <= 0.0 || x.len() < 2 {
        return x.to_vec();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let mut w: Vec<f64> = (-r..=r).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let sum = np::sum(&w);
    w.iter_mut().for_each(|w| *w /= sum);
    let last = x.len() as isize - 1;
    (0..=last)
        .map(|i| w.iter().zip(-r..=r).fold(DVec3::ZERO, |s, (&w, d)| s + w * x[(i + d).clamp(0, last) as usize]))
        .collect()
}

/// Where the forearm puts the hand (its nib point) on each frame: the nib's path low-passed over `follow` seconds and
/// pulled toward the nib wherever it would be more than `reach` from it.
pub fn heel_path(nib: &[DVec3], fps: f64, follow: f64, reach: f64) -> Vec<DVec3> {
    if reach <= 0.0 {
        return nib.to_vec();
    }
    let mut base = gauss(nib, follow * fps);
    for (b, &n) in base.iter_mut().zip(nib) {
        let d = n - *b;
        let far = d.length();
        if far > reach {
            *b = n - d * (reach / far);
        }
    }
    base
}

/// The least rotation turning the direction of `a` onto the direction of `b`.
fn turn(a: DVec3, b: DVec3) -> Result<DMat3> {
    let (a, b) = (a.normalize(), b.normalize());
    let (v, c) = (a.cross(b), a.dot(b));
    if c < -1.0 + 1e-9 {
        bail!("the wrist would turn the pen right round");
    }
    let k = DMat3::from_cols(DVec3::new(0.0, v.z, -v.y), DVec3::new(-v.z, 0.0, v.x), DVec3::new(v.y, -v.x, 0.0));
    Ok(DMat3::IDENTITY + k + (k * k) * (1.0 / (1.0 + c)))
}

/// Pen frames (origin the nib, axes the pen's) of a hand whose forearm puts the nib at `base` with the pen at the
/// writing rotations `r` and whose wrist turns the pen so the nib lands on `nib`: the turn is about the wrist joint (its
/// head in the pen's frame), the least turn that points the hand at the nib's point; what the turn cannot cover (nearer
/// or farther from the wrist) the heel slides.
pub fn pen_frames(nib: &[DVec3], base: &[DVec3], r: &[DMat3], target_in_wrist: &DMat4) -> Result<Vec<DMat4>> {
    let wrist = target_in_wrist.inverse().w_axis.truncate();
    nib.iter()
        .zip(base)
        .zip(r)
        .map(|((&n, &b), r)| {
            let pivot = b + *r * wrist;
            let turned = if (n - b).length() > 1e-7 { turn(b - pivot, n - pivot)? * *r } else { *r };
            Ok(DMat4::from_mat3_translation(turned, n))
        })
        .collect()
}

/// The index and distance of the first wrist farther from the shoulder than `share` of the arm's `length`.
pub fn first_miss(wrists: &[DVec3], shoulder: DVec3, length: f64, share: f64) -> Option<(usize, f64)> {
    wrists.iter().map(|w| w.distance(shoulder)).enumerate().find(|(_, d)| *d > share * length)
}

/// The index of the mark the tip is on or heading for at clip second `t` (the last one after them).
pub fn mark_at(spec: &Strokes, t: f64) -> usize {
    let n = spec.marks.len();
    match spec.marks.partition_point(|m| m.t0 <= t) {
        0 => 0,
        k if t <= spec.marks[k - 1].t1 || k == n => k - 1,
        k => k,
    }
}

/// (point, dir, palm) in the prop's frame of a hand lying flat on a surface's far corner on its own side (`left`: the
/// character's left hand lies on the surface's left), holding it down: the palm's centre `inset` inside both edges (or at
/// the surface point `at`: a short arm holds the page nearer) and `lift` over the paper, the fingers toward the far edge
/// and a little in, the palm on the surface.
pub fn steady_place(entry: &Table, left: bool, inset: f64, lift: f64, at: Option<DVec2>) -> Result<(DVec3, DVec3, DVec3)> {
    let s = surface_axes(entry)?;
    let [w, h] = floats(crate::nums::need(entry, "size")?)?[..] else { bail!("size: expected [width, height]") };
    let side = if left { -1.0 } else { 1.0 };
    let corner = match at {
        Some(at) => s.center + at.x * s.x + at.y * s.y,
        None => s.center + side * (0.5 * w - inset) * s.x + (0.5 * h - inset) * s.y,
    };
    let d = (s.y - 0.35 * side * s.x).normalize();
    Ok((corner - 0.06 * d + lift * s.normal, d, -s.normal))
}
