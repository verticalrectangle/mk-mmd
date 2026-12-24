//! The head's base surface: how far a point is outside the skull, the face on it and the neck under it.
//!
//! `f = head_field(numbers)`, the numbers as `head_shape.HeadShape.numbers` gives them. For points (..., 3), in metres and
//! negative inside: `f.phi(P, neck=True)` the whole, `f.hull(P)` the skull and the face's planes, `f.floor(P)` the jaw's
//! underside, `f.jaw_side(P)` the face less the underside; `f.surface(center, directions, reach, halvings)`: where rays from
//! the centre leave the head; `f.front(x, z, ahead, inside, halvings)`: where a line from the front (y = ahead) to a depth
//! inside the head first meets it.

use super::*;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const WORDS: &[Word] = &[("head_field", head_field)];
pub const KIND: &str = "head field";
pub const MEMBERS: &[&str] = &["floor", "front", "hull", "jaw_side", "phi", "surface"];

/// Points, or halvings times points, from which on all cores work.
const MANY: usize = 2000;

/// Two fields as one, blended over a distance k.
fn smin(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn smax(a: f64, b: f64, k: f64) -> f64 {
    -smin(-a, -b, k)
}

fn smoothstep(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Where a value lies among knots: the knot before it and how far past that; None before the first or after the last.
fn place(x: &[f64], v: f64) -> Result<usize, usize> {
    let last = x.len() - 1;
    if v <= x[0] {
        Err(0)
    } else if v >= x[last] {
        Err(last)
    } else {
        // the tables' knots are even, but for rounding
        let mut i = (((v - x[0]) / (x[last] - x[0]) * last as f64) as usize).min(last - 1);
        while x[i] > v {
            i -= 1;
        }
        while x[i + 1] <= v {
            i += 1;
        }
        Ok(i)
    }
}

fn between(x: &[f64], y: &[f64], v: f64, at: Result<usize, usize>) -> f64 {
    match at {
        Err(end) => y[end],
        Ok(i) => (y[i + 1] - y[i]) / (x[i + 1] - x[i]) * (v - x[i]) + y[i],
    }
}

/// Where `f` goes from below 0 at `lo` to above it at `hi`: what so many halvings of the way between come to. After the
/// first few the crossing is taken for the only one left, and most of the rest are told by a quicker search for it.
fn halved(mut lo: f64, mut hi: f64, halvings: usize, f: impl Fn(f64) -> f64) -> f64 {
    const FIRST: usize = 8;
    let (mut at_lo, mut at_hi) = (f64::NAN, f64::NAN);
    // the crossing lies between these, nearer than the halvings go
    let (mut a, mut b) = (lo, hi);
    for i in 0..halvings {
        if i == FIRST && at_lo < 0.0 && at_hi > 0.0 {
            (a, b) = (lo, hi);
            let (mut fa, mut fb) = (at_lo, at_hi);
            for _ in 0..12 {
                if b - a < 1e-13 {
                    break;
                }
                // a little past where the line between the two crosses, so that both ends close in
                let t = (a - fa * (b - a) / (fb - fa)).clamp(a, b);
                let past = (1e-3 * (b - a)).max(2e-14);
                let t = if t - a < b - t { t + past } else { t - past };
                let v = f(t);
                if v < 0.0 {
                    (a, fa) = (t, v);
                } else {
                    (b, fb) = (t, v);
                    if v == 0.0 {
                        break;
                    }
                }
            }
        }
        let mid = 0.5 * (lo + hi);
        let below = if i >= FIRST && mid <= a {
            true
        } else if i >= FIRST && mid >= b {
            false
        } else {
            let v = f(mid);
            if v < 0.0 {
                (at_lo, a) = (v, mid);
            } else {
                (at_hi, b) = (v, mid);
            }
            v < 0.0
        };
        if below { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// A smooth curve through knots, by their slopes.
#[derive(Debug)]
struct Curve {
    x: Vec<f64>,
    y: Vec<f64>,
    d: Vec<f64>,
}

impl Curve {
    fn at(&self, v: f64) -> f64 {
        let (x, y, d) = (&self.x, &self.y, &self.d);
        let v = v.clamp(x[0], x[x.len() - 1]);
        let k = (x.partition_point(|k| *k <= v).max(1) - 1).min(x.len() - 2);
        let h = x[k + 1] - x[k];
        let t = (v - x[k]) / h;
        let u = (1.0 - t) * (1.0 - t);
        (1.0 + 2.0 * t) * u * y[k] + t * u * h * d[k] + t * t * (3.0 - 2.0 * t) * y[k + 1] + t * t * (t - 1.0) * h * d[k + 1]
    }
}

#[derive(Debug)]
struct Nose {
    tip: f64,
    root: f64,
    base: f64,
    width: [f64; 3],
    round: f64,
    bridge: f64,
    under: f64,
    scale: f64,
}

impl Nose {
    /// Along the midline: 1 or so at the tip, nothing at the root and the base.
    fn rise(&self, z: f64) -> f64 {
        let ub = ((self.root - z) / (self.root - self.tip)).max(0.0);
        let uu = ((z - self.base) / (self.tip - self.base)).max(0.0);
        smin(ub.powf(self.bridge), uu.powf(self.under), self.round).max(0.0)
    }

    fn at(&self, x: f64, z: f64) -> f64 {
        let rise = self.rise(z);
        if rise == 0.0 {
            return 0.0;
        }
        let [root, tip, base] = self.width;
        let w = if z >= self.tip {
            tip + (root - tip) * ((z - self.tip) / (self.root - self.tip)).clamp(0.0, 1.0)
        } else {
            tip + (base - tip) * ((self.tip - z) / (self.tip - self.base)).clamp(0.0, 1.0)
        };
        self.scale * rise * (-(x / w) * (x / w)).exp()
    }
}

/// A face on the skull: its planes, what stands out of them, the jaw.
#[derive(Debug)]
struct Face {
    corner: f64,
    /// The section's exponent by height.
    square: [Vec<f64>; 2],
    /// The planes' slope and the rounding of their ridge, at the profiles' heights.
    slope: Vec<f64>,
    ridge: Vec<f64>,
    nose: Nose,
    lips: Vec<[f64; 3]>,
    lips_z: f64,
    lips_width: f64,
    /// bottom, top, fade, width, height
    bridge: [f64; 5],
    floor: Curve,
    lateral: f64,
    lateral_end: f64,
    round: f64,
}

impl Face {
    /// What stands out of the planes beside the nose: the lips and the bridge.
    fn others(&self, x: f64, z: f64) -> f64 {
        let across = (-(x.abs() / self.lips_width).powf(2.5)).exp();
        let lips: f64 = self.lips.iter().map(|&[dz, s, a]| a * (-((z - self.lips_z - dz) / s).powi(2)).exp() * across).sum();
        let [bottom, top, fade, width, height] = self.bridge;
        let win = smoothstep((z - bottom) / 0.010) * smoothstep((top - z) / fade);
        lips + height * (1.0 - (x / width).powi(2)).max(0.0).powi(2) * win
    }

    /// How far the face stands forward at a point; only the front of the head has one.
    fn relief(&self, p: DVec3) -> f64 {
        let front = smoothstep((-0.02 - p.y) / 0.03);
        if front == 0.0 { 0.0 } else { (self.nose.at(p.x, p.z) + self.others(p.x, p.z)) * front }
    }

    fn floor(&self, p: DVec3) -> f64 {
        const H: f64 = 1e-4;
        let side = 1.0 - smoothstep((p.y - self.lateral_end) / 0.03);
        let dy = (self.floor.at(p.y + H) - self.floor.at(p.y - H)) / (2.0 * H);
        let dx = 2.0 * self.lateral * p.x * side;
        let z = self.floor.at(p.y) + self.lateral * p.x * p.x * side;
        (z - p.z) / (1.0 + dx * dx + dy * dy).sqrt()
    }
}

#[derive(Debug)]
struct Neck {
    at: [f64; 2],
    radius: [f64; 2],
    blend: f64,
    top: f64,
}

#[derive(Debug)]
struct Field {
    /// Heights, and there the half width, the front and the back.
    z: Vec<f64>,
    wide: Vec<f64>,
    front: Vec<f64>,
    back: Vec<f64>,
    top: f64,
    bottom: f64,
    /// The section's exponent in front (of a skull without a face) and behind.
    square: [f64; 2],
    /// Soft lumps of a skull without a face: centre, radii, blend.
    lumps: Vec<(DVec3, DVec3, f64)>,
    neck: Neck,
    face: Option<Face>,
}

impl Field {
    fn hull(&self, p: DVec3) -> f64 {
        let at = place(&self.z, p.z);
        let read = |y: &[f64]| between(&self.z, y, p.z, at);
        let (wide, front, back) = (read(&self.wide).max(1e-4), read(&self.front), read(&self.back));
        let edge = self.face.as_ref().map_or(front, |f| front - f.corner);
        let middle = 0.5 * (edge + back);
        let ahead = p.y < middle;
        let deep = (if ahead { middle - edge } else { back - middle }).max(1e-4);
        let n = match &self.face {
            _ if !ahead => self.square[1],
            None => self.square[0],
            Some(Face { square: [z, n], .. }) => between(z, n, p.z, place(z, p.z)),
        };
        let (u, v) = (p.x.abs() / wide, (p.y - middle).abs() / deep);
        let mut d = ((u.powf(n) + v.powf(n)).powf(1.0 / n) - 1.0) * wide.min(deep);
        if let Some(f) = &self.face
            && ahead
        {
            let (s, r) = (read(&f.slope), read(&f.ridge));
            let off = s * ((p.x * p.x + r * r).sqrt() - r);
            d = smax(d, (front + off - p.y) / (1.0 + s * s).sqrt(), f.corner);
        }
        d.max((p.z - self.top).max(self.bottom - p.z))
    }

    /// The skull with the face pushed out of it.
    fn faced(&self, f: &Face, p: DVec3) -> f64 {
        self.hull(DVec3::new(p.x, p.y + f.relief(p), p.z))
    }

    fn phi(&self, p: DVec3, neck: bool) -> f64 {
        let d = match &self.face {
            Some(f) => smax(self.faced(f, p), f.floor(p), f.round),
            None => self.lumps.iter().fold(self.hull(p), |d, (c, r, k)| smin(d, (((p - *c) / *r).length() - 1.0) * r.min_element(), *k)),
        };
        if !neck {
            return d;
        }
        let Neck { at, radius, blend, top } = &self.neck;
        let r = ((p.x - at[0]) / radius[0]).hypot((p.y - at[1]) / radius[1]);
        smin(d, ((r - 1.0) * radius[0].min(radius[1])).max(p.z - top), *blend)
    }

    /// Where a ray from inside leaves the head.
    fn leaves(&self, from: DVec3, along: DVec3, reach: f64, halvings: usize) -> DVec3 {
        from + along * halved(0.0, reach, halvings, |t| self.phi(from + along * t, true))
    }
}

/// The numbers a file gives for a thing, by name.
struct Numbers<'a>(&'a Value);

impl Numbers<'_> {
    fn get(&self, name: &str) -> Res<Value> {
        let Value::Dict(d) = self.0 else { return Err(wrong("a table of numbers is needed")) };
        d.get().named(name).cloned().ok_or_else(|| value_error(format!("head_field: {name} is missing")))
    }

    fn one(&self, name: &str) -> Res<f64> {
        self.get(name)?.need_number(name)
    }

    fn some<const N: usize>(&self, name: &str) -> Res<[f64; N]> {
        self.get(name)?.point::<N>(name)
    }

    fn all(&self, name: &str) -> Res<Vec<f64>> {
        self.get(name)?.numbers(name)
    }
}

fn face(v: &Value, field: &Field) -> Res<Face> {
    let n = Numbers(v);
    let [tip_y, tip] = n.some("tip")?;
    let [root, base, round, bridge, under] = n.some("nose")?;
    let [x, y, d] = ["floor_x", "floor_y", "floor_d"].map(|k| n.all(k));
    let mut f = Face {
        corner: n.one("corner")?,
        square: [n.all("n_z")?, n.all("n_v")?],
        slope: n.all("slope")?,
        ridge: n.all("ridge")?,
        nose: Nose { tip, root, base, width: n.some("nose_width")?, round, bridge, under, scale: 1.0 },
        lips: n.get("bumps")?.rows::<3>("bumps")?,
        lips_z: n.one("mouth_z")?,
        lips_width: n.one("lips_width")?,
        bridge: n.some("bridge")?,
        floor: Curve { x: x?, y: y?, d: d? },
        lateral: n.one("lateral")?,
        lateral_end: n.one("lateral_end")?,
        round: n.one("round")?,
    };
    // the nose comes out so far that its point, over the face and its other features, is the tip
    let highest = (0..=800).map(|i| f.nose.rise(base + (root - base) * i as f64 / 800.0)).fold(0.0, f64::max);
    let under = between(&field.z, &field.front, tip, place(&field.z, tip)) - f.others(0.0, tip);
    f.nose.scale = (under - tip_y) / highest.max(1e-6);
    Ok(f)
}

fn head_field(c: &Call) -> Res<Value> {
    static NEXT: AtomicU64 = AtomicU64::new(1 << 41);
    c.only(&["numbers"])?;
    let n = Numbers(c.need(0, "numbers")?);
    let [x, y, rx, ry, blend, top] = n.some("neck")?;
    let lumps = n.get("lumps")?;
    let lumps = if lumps.length()? == 0 { Vec::new() } else { lumps.rows::<7>("lumps")? };
    let mut f = Field {
        z: n.all("z")?,
        wide: n.all("wide")?,
        front: n.all("front")?,
        back: n.all("back")?,
        top: n.one("top")?,
        bottom: n.one("bottom")?,
        square: n.some("square")?,
        lumps: lumps.into_iter().map(|[x, y, z, a, b, c, k]| (DVec3::new(x, y, z), DVec3::new(a, b, c), k)).collect(),
        neck: Neck { at: [x, y], radius: [rx, ry], blend, top },
        face: None,
    };
    let v = n.get("face")?;
    if !v.is_none() {
        f.face = Some(face(&v, &f)?);
    }
    let long = f.z.len();
    if long < 2 || [&f.wide, &f.front, &f.back].into_iter().chain(f.face.iter().flat_map(|f| [&f.slope, &f.ridge])).any(|v| v.len() != long) {
        return Err(value_error("head_field: a number for every height is needed"));
    }
    Ok(Handle::new(KIND, NEXT.fetch_add(1, Ordering::Relaxed), Arc::new(f)).into())
}

pub fn method(of: &Handle, name: &str, c: &Call) -> Res<Option<Value>> {
    let f = of.of::<Field>().ok_or_else(|| wrong("a head field is needed"))?;
    let faced = || f.face.as_ref().ok_or_else(|| value_error("a skull without a face has no jaw"));
    let each = |at: &(dyn Fn(DVec3) -> f64 + Sync)| -> Res<Option<Value>> {
        let p = points(c, 0, "points")?;
        let shape = array(c, 0, "points")?.shape().to_vec();
        let d: Vec<f64> = if p.len() > MANY { p.par_iter().map(|p| at(*p)).collect() } else { p.iter().map(|p| at(*p)).collect() };
        Ok(Some(Array::floats(d, &shape[..shape.len() - 1]).value()))
    };
    match name {
        "phi" => {
            c.only(&["points", "neck"])?;
            let neck = c.get(1, "neck").map_or(Ok(true), Value::truthy)?;
            each(&|p| f.phi(p, neck))
        }
        "hull" => each(&|p| f.hull(p)),
        "floor" => {
            let face = faced()?;
            each(&|p| face.floor(p))
        }
        "jaw_side" => {
            let face = faced()?;
            each(&|p| f.faced(face, p) - face.floor(p))
        }
        "front" => {
            c.only(&["x", "z", "ahead", "inside", "halvings"])?;
            let (x, z) = (array(c, 0, "x")?, floats(c, 1, "z")?);
            let [ahead, inside] = [(2, "ahead"), (3, "inside")].map(|(i, name)| c.need(i, name).and_then(|v| v.need_number(name)));
            let (ahead, inside, halvings) = (ahead?, inside?, c.need(4, "halvings")?.need_whole("halvings")?.max(0) as usize);
            let xs = x.to_floats();
            if xs.len() != z.len() {
                return Err(value_error("front: a z for every x is needed"));
            }
            let one = |(x, z): (&f64, &f64)| {
                // negative ahead of the crossing, as `halved` has it
                [*x, halved(ahead, inside, halvings, |y| -f.phi(DVec3::new(*x, y, *z), true)), *z]
            };
            let at: Vec<[f64; 3]> = if z.len() * halvings > MANY { xs.par_iter().zip(&z).map(one).collect() } else { xs.iter().zip(&z).map(one).collect() };
            Ok(Some(Array::floats(at.into_flattened(), &[x.shape(), &[3]].concat()).value()))
        }
        "surface" => {
            c.only(&["center", "directions", "reach", "halvings"])?;
            let (from, reach) = (point(c, 0, "center")?, c.need(2, "reach")?.need_number("reach")?);
            let (along, halvings) = (points(c, 1, "directions")?, c.need(3, "halvings")?.need_whole("halvings")?.max(0) as usize);
            let one = |d: &DVec3| f.leaves(from, *d, reach, halvings).to_array();
            let at = if along.len() * halvings > MANY { along.par_iter().map(one).collect() } else { along.iter().map(one).collect() };
            Ok(Some(of_rows(at)))
        }
        _ => Ok(None),
    }
}
