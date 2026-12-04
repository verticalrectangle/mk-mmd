//! Animation curves: a keyframed curve's value at a frame, as Blender's `FCurve.evaluate` gives it.
//!
//! What Blender 4.2 does, as its numbers show it (`tests/blender/fcurve_cases.py`):
//! - Outside the keys (at or before the first, at or after the last) the curve is extrapolated. It holds the end key's
//!   value when the curve's extrapolation is constant, when that key's interpolation is constant, or when the curve is
//!   discrete. Linear extrapolation from a linear end key continues the straight line through it and its neighbour
//!   (a lone linear key holds); from a Bezier end key it continues along the key's outer handle (left handle before
//!   the curve, right handle after it).
//! - A frame within 1e-4 of a key (measured in 32-bit floats) takes that key's value.
//! - Between two keys the earlier key's interpolation rules: constant holds its value, linear interpolates, Bezier
//!   follows the cubic through the earlier key, its right handle, the later key's left handle and the later key.
//!   Before that, each handle longer in time than the segment is shortened toward its key, keeping its direction, to
//!   the segment's span (each on its own: two handles that together overlap are left so, unlike the older Blender
//!   that scaled them by their sum; the cases show 4.2 does not). The curve's value at a frame is the cubic's value at
//!   the parameter where its time equals the frame. Where the time cubic has three real roots, Blender takes the
//!   largest if it lies within [-1e-10, 1.000001], otherwise the smallest there, otherwise the middle one; with none
//!   there the value is 0. A segment whose keys and handles all hold one value (within `f32::EPSILON`) is that value.
//! - A curve on an integer or boolean property rounds its value half up.
//!
//! Handles are taken as the scene stores them: Blender recomputes auto and aligned handles when keys are edited, not
//! when it evaluates.
//!
//! Rounding: Blender evaluates at a 32-bit frame, in 32-bit floats; the order of its operations decides the last bit
//! (a linear segment in 64 bits, or in 32 bits in another order, rounds one float step off it on about 1 value in 6;
//! a Bezier's time cubic formed in 64 bits moves a steep segment's value by 5e-5 at frames beyond ~1000). So we take
//! the frame as a 32-bit float and compute each value in 32-bit floats in Blender's order (`linear_value`,
//! `extrapolated_value`, `integer_value`, `bezier_time_cubic`, `bezier_value_at`); only the Bezier parameter is
//! solved in 64 bits (Blender's solve is in double too) and kept as a 32-bit float. The values are then bit-equal to
//! Blender's on every case of every interpolation but for Bezier segments with handles shortened to the span (99 %
//! of those frames): at a triple root of the time cubic (both handles shortened, time flat at mid-segment) the root is
//! ill-conditioned and Blender's closed-form solve and our bisection part, by up to 3.4e-6 of the value range.
//! Not implemented (an `Err` when the curve is made): the easing interpolations (sine, quad, cubic, quart, quint,
//! expo, circ, back, bounce, elastic) and curve modifiers (cyclic extrapolation is one).

use anyhow::{bail, Result};

/// How a key's segment, from it to the next key, interpolates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interpolation {
    Constant,
    Linear,
    Bezier,
}

impl Interpolation {
    /// From Blender's name (`Keyframe.interpolation`); an easing is an `Err` naming it.
    pub fn from_blender(name: &str) -> Result<Self> {
        match name {
            "CONSTANT" => Ok(Self::Constant),
            "LINEAR" => Ok(Self::Linear),
            "BEZIER" => Ok(Self::Bezier),
            "SINE" | "QUAD" | "CUBIC" | "QUART" | "QUINT" | "EXPO" | "CIRC" | "BACK" | "BOUNCE" | "ELASTIC" => {
                bail!("fcurve: keyframe interpolation {name} (an easing) is not implemented")
            }
            _ => bail!("fcurve: unknown keyframe interpolation {name:?}"),
        }
    }
}

/// What a curve does before its first key and after its last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extrapolation {
    Constant,
    Linear,
}

impl Extrapolation {
    /// From Blender's name (`FCurve.extrapolation`).
    pub fn from_blender(name: &str) -> Result<Self> {
        match name {
            "CONSTANT" => Ok(Self::Constant),
            "LINEAR" => Ok(Self::Linear),
            _ => bail!("fcurve: unknown extrapolation {name:?}"),
        }
    }
}

/// A key: its frame and value, its handles as the scene stores them (`[frame, value]`), its segment's interpolation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Key {
    pub frame: f64,
    pub value: f64,
    pub left: [f64; 2],
    pub right: [f64; 2],
    pub interpolation: Interpolation,
}

/// What Blender marks a curve with from the property it animates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ValueKind {
    /// Boolean and enum properties: every segment and both ends hold.
    pub discrete: bool,
    /// Integer, boolean and enum properties: the value rounded half up.
    pub integer: bool,
}

/// A keyframed curve, keys in increasing frame order.
#[derive(Clone, Debug)]
pub struct Curve {
    keys: Vec<Key>,
    extrapolation: Extrapolation,
    kind: ValueKind,
}

/// How near a key (in frames) a frame takes the key's value.
const KEY_SNAP: f32 = 1e-4;
/// The parameter window a Bezier segment's time root must lie in.
const T_MIN: f64 = -1e-10;
const T_MAX: f64 = 1.000001;

impl Curve {
    /// A curve of `keys` (sorted by frame; with none it is 0 everywhere). `modifiers` names the curve's modifiers
    /// (Blender's `FModifier.type`): none is implemented, so any is an `Err`.
    pub fn new(keys: Vec<Key>, extrapolation: Extrapolation, kind: ValueKind, modifiers: &[&str]) -> Result<Self> {
        if !modifiers.is_empty() {
            bail!("fcurve: curve modifiers are not implemented ({})", modifiers.join(", "));
        }
        if let Some(i) = keys.windows(2).position(|w| !(w[0].frame <= w[1].frame)) {
            bail!("fcurve: keys not sorted by frame (key {i} at {}, then {})", keys[i].frame, keys[i + 1].frame);
        }
        Ok(Self { keys, extrapolation, kind })
    }

    pub fn keys(&self) -> &[Key] {
        &self.keys
    }

    /// The value at `frame`, taken as Blender takes it, a 32-bit float (at frame 100,000 its step is 1/128).
    pub fn eval(&self, frame: f64) -> f64 {
        let frame = frame as f32 as f64;
        let n = self.keys.len();
        if n < 2 || frame <= self.keys[0].frame || self.keys[n - 1].frame <= frame {
            return self.outside(frame);
        }
        let i = self.keys.partition_point(|k| k.frame <= frame) - 1;
        self.rounded(self.within(frame, i))
    }

    /// The values at `frames` (increasing) into `out` (as long): `eval` of each, found in one walk along the keys,
    /// O(keys + frames).
    pub fn sample(&self, frames: &[f64], out: &mut [f64]) {
        assert_eq!(frames.len(), out.len(), "fcurve: sample's frames and out differ in length");
        let n = self.keys.len();
        let mut i = 0;
        for (&frame, o) in frames.iter().zip(out.iter_mut()) {
            let frame = frame as f32 as f64;
            *o = if n < 2 || frame <= self.keys[0].frame || self.keys[n - 1].frame <= frame {
                self.outside(frame)
            } else {
                while self.keys[i + 1].frame <= frame {
                    i += 1;
                }
                self.rounded(self.within(frame, i))
            };
        }
    }

    fn rounded(&self, v: f64) -> f64 {
        if self.kind.integer {
            integer_value(v)
        } else {
            v
        }
    }

    /// No keys, one key, or a frame at or beyond either end.
    fn outside(&self, frame: f64) -> f64 {
        let Some(first) = self.keys.first() else { return 0.0 };
        let n = self.keys.len();
        let before = frame <= first.frame;
        let end = if before { first } else { &self.keys[n - 1] };
        let hold = self.extrapolation == Extrapolation::Constant
            || self.kind.discrete
            || end.interpolation == Interpolation::Constant
            || (end.interpolation == Interpolation::Linear && n == 1);
        if hold {
            return self.rounded(end.value);
        }
        // The point the line runs through besides the end key.
        let toward = match (end.interpolation, before) {
            (Interpolation::Linear, true) => [self.keys[1].frame, self.keys[1].value],
            (Interpolation::Linear, false) => [self.keys[n - 2].frame, self.keys[n - 2].value],
            (_, true) => end.left,
            (_, false) => end.right,
        };
        self.rounded(extrapolated_value(frame, [end.frame, end.value], toward))
    }

    /// A frame strictly between key `i` and key `i + 1`.
    fn within(&self, frame: f64, i: usize) -> f64 {
        let (a, b) = (&self.keys[i], &self.keys[i + 1]);
        let near = |k: &Key| (frame as f32 - k.frame as f32).abs() <= KEY_SNAP;
        if near(a) {
            return a.value;
        }
        if near(b) {
            return b.value;
        }
        if self.kind.discrete {
            return a.value;
        }
        match a.interpolation {
            Interpolation::Constant => a.value,
            Interpolation::Linear => linear_value(frame, [a.frame, a.value], [b.frame, b.value]),
            Interpolation::Bezier => bezier_value(frame, a, b),
        }
    }
}

/// An integer-valued curve's value rounded half up, in 32-bit floats as Blender rounds it.
pub fn integer_value(v: f64) -> f64 {
    (v as f32 + 0.5).floor() as f64
}

/// A linear segment from key `a` to key `b` (`[frame, value]`) at `frame`, in 32-bit floats in Blender's order:
/// `y0 + ((t - x0) (y1 - y0)) / (x1 - x0)`, bit-equal to Blender (the same line in 64 bits rounds one float step
/// off it on 1 value in 6). A zero-length segment is `a`'s value.
pub fn linear_value(frame: f64, a: [f64; 2], b: [f64; 2]) -> f64 {
    let (t, x0, y0, x1, y1) = (frame as f32, a[0] as f32, a[1] as f32, b[0] as f32, b[1] as f32);
    if x1 == x0 {
        return a[1];
    }
    (y0 + ((t - x0) * (y1 - y0)) / (x1 - x0)) as f64
}

/// Linear extrapolation from the end key `end` along the line to `toward` (its neighbouring key, or its outer handle
/// for a Bezier key), all `[frame, value]`, at `frame`; in 32-bit floats in Blender's order: the slope first, then
/// `y - slope (x - t)`. A line of no length in time holds the key's value.
pub fn extrapolated_value(frame: f64, end: [f64; 2], toward: [f64; 2]) -> f64 {
    let (t, x, y, nx, ny) = (frame as f32, end[0] as f32, end[1] as f32, toward[0] as f32, toward[1] as f32);
    if nx == x {
        return end[1];
    }
    (y - ((ny - y) / (nx - x)) * (x - t)) as f64
}

/// The Bezier segment from key `a` to key `b` at `frame`.
fn bezier_value(frame: f64, a: &Key, b: &Key) -> f64 {
    // A flat segment (all four values within f32::EPSILON) is its value.
    let ys = [a.value, a.right[1], b.left[1], b.value];
    let (lo, hi) = ys.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &y| (l.min(y), h.max(y)));
    if hi - lo < f32::EPSILON as f64 {
        return a.value;
    }
    match segment_parameter(bezier_time_cubic(frame, a.frame, a.right[0], b.left[0], b.frame)) {
        Some(t) => bezier_value_at(t, [a.frame, a.value], a.right, b.left, [b.frame, b.value]),
        None => 0.0,
    }
}

/// A Bezier segment's value at parameter `t` (the root of `bezier_time_cubic`), from key `a` (right handle `ar`) to
/// key `b` (left handle `bl`), all `[frame, value]`; rounded as Blender rounds it: `t`, the handles' values (shrunk
/// with their times), the cubic's coefficients and its sum in 32-bit floats.
pub fn bezier_value_at(t: f64, a: [f64; 2], ar: [f64; 2], bl: [f64; 2], b: [f64; 2]) -> f64 {
    let (x0, x3) = (a[0] as f32, b[0] as f32);
    let span = x3 - x0;
    let fit = |key: [f32; 2], handle: [f64; 2]| {
        let h = [handle[0] as f32, handle[1] as f32];
        let dx = h[0] - key[0];
        if dx.abs() > span { key[1] + (h[1] - key[1]) * (span / dx.abs()) } else { h[1] }
    };
    let (y0, y3) = (a[1] as f32, b[1] as f32);
    let y1 = fit([x0, y0], ar);
    let y2 = fit([x3, y3], bl);
    let c1 = 3.0 * (y1 - y0);
    let c2 = 3.0 * ((y0 - 2.0 * y1) + y2);
    let c3 = (y3 - y0) + 3.0 * (y1 - y2);
    let t = t as f32;
    let tt = t * t;
    (((y0 + t * c1) + tt * c2) + (tt * t) * c3) as f64
}

/// A Bezier segment's time less `frame` as a cubic in its parameter, `[c0, c1, c2, c3]` for `c0 + c1 t + c2 t² +
/// c3 t³`, from the keys' frames (`key_a`, `key_b`) and the handles' (`right_a`, `left_b`), each handle shrunk to at
/// most the segment's span. Formed as Blender forms it, in 32-bit floats, each operation rounded, in this order:
/// `x - frame`, `3 (x1 - x0)`, `3 ((x0 - 2 x1) + x2)`, `(x3 - x0) + 3 (x1 - x2)`. At frames beyond ~1000 a frame's
/// 32-bit step (6e-5 and up) makes that rounding move the root by as much: a steep segment's value by 5e-5 and more.
pub fn bezier_time_cubic(frame: f64, key_a: f64, right_a: f64, left_b: f64, key_b: f64) -> [f64; 4] {
    let (x0, x3) = (key_a as f32, key_b as f32);
    let span = x3 - x0;
    let fit = |key: f32, handle: f64| {
        let h = handle as f32;
        let out = h - key;
        if out.abs() > span { key + out * (span / out.abs()) } else { h }
    };
    let (x1, x2) = (fit(x0, right_a), fit(x3, left_b));
    [
        (x0 - frame as f32) as f64,
        (3.0 * (x1 - x0)) as f64,
        (3.0 * ((x0 - 2.0 * x1) + x2)) as f64,
        ((x3 - x0) + 3.0 * (x1 - x2)) as f64,
    ]
}

fn poly(c: &[f64; 4], t: f64) -> f64 {
    ((c[3] * t + c[2]) * t + c[1]) * t + c[0]
}

/// The parameter Blender takes among the real roots of the time cubic `c` (see the module's doc).
fn segment_parameter(c: [f64; 4]) -> Option<f64> {
    let inside = |t: &f64| (T_MIN..=T_MAX).contains(t);
    if c[3] != 0.0 {
        let (r, n) = cubic_roots(&c);
        let order: &[usize] = match n {
            3 => &[2, 0, 1],
            // A double root: the simple root first.
            2 => {
                let double_low = poly_deriv(&c, r[0]).abs() <= poly_deriv(&c, r[1]).abs();
                if double_low { &[1, 0] } else { &[0, 1] }
            }
            _ => &[0],
        };
        return order.iter().map(|&k| r[k]).find(inside);
    }
    if c[2] != 0.0 {
        let disc = c[1] * c[1] - 4.0 * c[2] * c[0];
        if disc < 0.0 {
            return None;
        }
        let d = disc.sqrt();
        // `(-c1 - d) / 2c2` first: the smaller root when c2 > 0, the larger otherwise.
        let (r1, r2) = ((-c[1] - d) / (2.0 * c[2]), (-c[1] + d) / (2.0 * c[2]));
        return [r1, r2].into_iter().find(inside);
    }
    if c[1] != 0.0 {
        return Some(-c[0] / c[1]).filter(inside);
    }
    (c[0] == 0.0).then_some(0.0)
}

fn poly_deriv(c: &[f64; 4], t: f64) -> f64 {
    (3.0 * c[3] * t + 2.0 * c[2]) * t + c[1]
}

/// The distinct real roots of a cubic (`c[3] != 0`), ascending: found by bisection on the pieces where it is
/// monotone, so ill-conditioned coefficients (a nearly vanishing `c[3]`) cost accuracy only near double roots.
fn cubic_roots(c: &[f64; 4]) -> ([f64; 3], usize) {
    // Every root lies within this bound (Cauchy's).
    let bound = 1.0 + c[..3].iter().fold(0.0f64, |m, &x| m.max((x / c[3]).abs()));
    // Turning points: roots of 3 c3 t² + 2 c2 t + c1.
    let (qa, qb, qc) = (3.0 * c[3], 2.0 * c[2], c[1]);
    let disc = qb * qb - 4.0 * qa * qc;
    let mut edges = [-bound, 0.0, 0.0, bound];
    let mut ne = 2;
    if disc > 0.0 {
        let d = disc.sqrt();
        // The quadratic's roots without cancellation (q != 0 as disc > 0).
        let q = -0.5 * (qb + if qb >= 0.0 { d } else { -d });
        let (mut t1, mut t2) = (q / qa, qc / q);
        if t1 > t2 {
            std::mem::swap(&mut t1, &mut t2);
        }
        edges = [-bound, t1.clamp(-bound, bound), t2.clamp(-bound, bound), bound];
        ne = 4;
    } else {
        edges[1] = bound;
    }
    let mut roots = [0.0; 3];
    let mut n = 0;
    for w in edges[..ne].windows(2) {
        let (lo, hi) = (w[0], w[1]);
        let (flo, fhi) = (poly(c, lo), poly(c, hi));
        let r = if flo == 0.0 {
            lo
        } else if fhi == 0.0 {
            hi
        } else if (flo < 0.0) != (fhi < 0.0) {
            bisect(c, lo, hi, flo < 0.0)
        } else {
            continue;
        };
        if n == 0 || r != roots[n - 1] {
            roots[n] = r;
            n += 1;
        }
    }
    (roots, n)
}

/// The root of `c` in `[lo, hi]`, where it changes sign once (rising when `rising`).
fn bisect(c: &[f64; 4], mut lo: f64, mut hi: f64, rising: bool) -> f64 {
    loop {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            return mid;
        }
        let f = poly(c, mid);
        if f == 0.0 {
            return mid;
        }
        if (f < 0.0) == rising {
            lo = mid;
        } else {
            hi = mid;
        }
    }
}
