//! Small maths the build's stages share: polylines, curves kept as `(t, value)` pairs, Python's rounding to a whole
//! number, file name patterns. Grade A where a choice or a frame comes of it.

use glam::{DMat3, DVec3};
use mk_base::np;

/// `v` as a unit vector; the zero vector stays zero.
#[inline]
pub fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-12)
}

/// Python's `round(x)`: the nearest whole number, a half to the even one.
#[inline]
pub fn whole(x: f64) -> i64 {
    np::rint(x) as i64
}

/// The frame of clip second `t` (the build's rounding, `core.transition.frame_of`).
#[inline]
pub fn frame_of(t: f64, fps: f64, frame0: f64) -> i64 {
    whole(frame0 + t * fps)
}

/// 0 at 0 and below, 1 at 1 and above, flat at both ends.
#[inline]
pub fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// `numpy.gradient(a, axis=0)` of points one apart.
pub fn gradient(p: &[DVec3]) -> Vec<DVec3> {
    let n = p.len();
    (0..n)
        .map(|i| match i {
            0 => p[1.min(n - 1)] - p[0],
            i if i == n - 1 => p[i] - p[i - 1],
            i => (p[i + 1] - p[i - 1]) / 2.0,
        })
        .collect()
}

/// Unit tangents of a polyline (central differences, one-sided at the ends).
pub fn tangents(p: &[DVec3]) -> Vec<DVec3> {
    let mut t = gradient(p);
    t.iter_mut().for_each(|v| *v = unit(*v));
    t
}

/// The arc length at each point of a polyline, from 0.
pub fn arclen(p: &[DVec3]) -> Vec<f64> {
    let mut s = 0.0;
    let mut out = Vec::with_capacity(p.len());
    if !p.is_empty() {
        out.push(0.0);
    }
    for w in p.windows(2) {
        s += (w[1] - w[0]).length();
        out.push(s);
    }
    out
}

/// Where `x` lies among the sorted places `xp`: `(i, how far past xp[i])`, or the end it is beyond.
#[derive(Clone, Copy)]
pub enum At {
    Before,
    After,
    In(usize, f64),
}

/// `numpy.interp`'s search. `xp` is not empty.
#[inline]
pub fn locate(x: f64, n: usize, xp: impl Fn(usize) -> f64) -> At {
    let (mut lo, mut hi) = (0, n);
    while lo < hi {
        let m = (lo + hi) / 2;
        if xp(m) <= x { lo = m + 1 } else { hi = m }
    }
    match lo {
        0 => At::Before,
        i if i == n => At::After,
        i => At::In(i - 1, x - xp(i - 1)),
    }
}

/// `numpy.interp(x, ts, vs)` of a curve kept as `(t, value)` pairs in order of time; not empty.
pub fn along(keys: &[(f64, f64)], x: f64) -> f64 {
    match locate(x, keys.len(), |i| keys[i].0) {
        At::Before => keys[0].1,
        At::After => keys[keys.len() - 1].1,
        At::In(i, d) => {
            let ((x0, y0), (x1, y1)) = (keys[i], keys[i + 1]);
            (y1 - y0) / (x1 - x0) * d + y0
        }
    }
}

/// `numpy.interp` of points over the places `s` (each axis on its own).
pub fn along_points(s: &[f64], p: &[DVec3], x: f64) -> DVec3 {
    match locate(x, s.len(), |i| s[i]) {
        At::Before => p[0],
        At::After => p[p.len() - 1],
        At::In(i, d) => (p[i + 1] - p[i]) / (s[i + 1] - s[i]) * d + p[i],
    }
}

/// The rotation of `a` radians about z.
pub fn rot_z(a: f64) -> DMat3 {
    let (s, c) = a.sin_cos();
    DMat3::from_cols_array(&[c, s, 0.0, -s, c, 0.0, 0.0, 0.0, 1.0])
}

/// Python's `fnmatch.fnmatchcase`: `*`, `?`, `[abc]`, `[a-z]`, `[!abc]`.
pub fn fnmatch(name: &str, pattern: &str) -> bool {
    let (s, p): (Vec<char>, Vec<char>) = (name.chars().collect(), pattern.chars().collect());
    let (mut i, mut j) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while i < s.len() {
        let step = match p.get(j) {
            Some('*') => {
                star = Some((i, j));
                j += 1;
                continue;
            }
            Some('?') => Some(j + 1),
            Some('[') => match class(&p[j..]) {
                Some((len, set, not)) => (holds(set, s[i]) != not).then_some(j + len),
                None => (s[i] == '[').then_some(j + 1),
            },
            Some(&c) => (c == s[i]).then_some(j + 1),
            None => None,
        };
        match (step, star) {
            (Some(to), _) => (i, j) = (i + 1, to),
            (None, Some((at, sj))) => {
                star = Some((at + 1, sj));
                (i, j) = (at + 1, sj + 1);
            }
            (None, None) => return false,
        }
    }
    p[j..].iter().all(|&c| c == '*')
}

/// The bracket at the start of `p`: its length, what is in it and whether it is negated; `None` when it never closes.
fn class(p: &[char]) -> Option<(usize, &[char], bool)> {
    let not = p.get(1) == Some(&'!');
    let from = 1 + not as usize;
    // a `]` right after the opening is one of the set
    let end = (from + 1..p.len()).find(|&k| p[k] == ']')?;
    Some((end + 1, &p[from..end], not))
}

fn holds(set: &[char], c: char) -> bool {
    let mut i = 0;
    while i < set.len() {
        if i + 2 < set.len() && set[i + 1] == '-' {
            if set[i] <= c && c <= set[i + 2] {
                return true;
            }
            i += 3;
        } else if set[i] == c {
            return true;
        } else {
            i += 1;
        }
    }
    false
}

/// Keys over time: `[clip second, value]`.
pub type Keys = Vec<[f64; 2]>;

/// A curve eased from each of its keys to the next (`core.perform.eased_keys`): held before the first and after the last,
/// passing a key it only goes through on its way up or down without stopping, never going beyond a key.
pub struct Eased {
    /// time, value and the rate it passes it at (per second)
    keys: Vec<[f64; 3]>,
}

impl Eased {
    pub fn new(keys: &[[f64; 2]]) -> Self {
        let mut k: Vec<[f64; 3]> = keys.iter().map(|k| [k[0], k[1], 0.0]).collect();
        k.sort_by(|a, b| np::order(a[0], b[0]).then(np::order(a[1], b[1])));
        for i in 1..k.len().saturating_sub(1) {
            let ([t0, v0, _], [t1, v1, _], [t2, v2, _]) = (k[i - 1], k[i], k[i + 1]);
            let (h0, h1) = (t1 - t0, t2 - t1);
            let (d0, d1) = ((v1 - v0) / h0.max(1e-6), (v2 - v1) / h1.max(1e-6));
            if h0 > 1e-6 && h1 > 1e-6 && d0 * d1 > 0.0 {
                let (w1, w2) = (2.0 * h1 + h0, h1 + 2.0 * h0);
                k[i][2] = (w1 + w2) / (w1 / d0 + w2 / d1);
            }
        }
        Eased { keys: k }
    }

    /// The value at `t`; 0 without keys.
    pub fn at(&self, t: f64) -> f64 {
        let k = &self.keys;
        let i = k.partition_point(|k| k[0] <= t);
        if i == 0 || k.len() < 2 {
            return k.first().map_or(0.0, |k| k[1]);
        }
        let i = i.min(k.len() - 1);
        let ([t0, v0, m0], [t1, v1, m1]) = (k[i - 1], k[i]);
        let h = (t1 - t0).max(1e-6);
        let u = ((t - t0) / h).clamp(0.0, 1.0);
        let (u2, u3) = (u * u, u * u * u);
        (2.0 * u3 - 3.0 * u2 + 1.0) * v0
            + (u3 - 2.0 * u2 + u) * h * m0
            + (3.0 * u2 - 2.0 * u3) * v1
            + (u3 - u2) * h * m1
    }

    /// The rate at `t` (per second): zero before the first key, after the last and at every stop.
    pub fn rate(&self, t: f64) -> f64 {
        let k = &self.keys;
        let i = k.partition_point(|k| k[0] <= t);
        if i == 0 || i == k.len() {
            return 0.0;
        }
        let ([t0, v0, m0], [t1, v1, m1]) = (k[i - 1], k[i]);
        let h = (t1 - t0).max(1e-6);
        let u = (t - t0) / h;
        (6.0 * u * u - 6.0 * u) * (v0 - v1) / h
            + (3.0 * u * u - 4.0 * u + 1.0) * m0
            + (3.0 * u * u - 2.0 * u) * m1
    }
}

/// [`Eased`] at many times.
pub fn eased_keys(ts: &[f64], keys: &[[f64; 2]]) -> Vec<f64> {
    let e = Eased::new(keys);
    ts.iter().map(|t| e.at(*t)).collect()
}
