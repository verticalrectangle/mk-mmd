//! What several grips are made of: soft minima and contact places, finger against finger, the arm that carries the hand.

use anyhow::{Result, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::py_round;
use serde_json::{Value, json};

use super::ad::{M3, Num, V3};
use super::hand::{BONES, DOF, Hand, INDEX, LITTLE, MIDDLE, Posed, RING, THUMB, Work, bone, unit};
use super::lsq::Sink;
use super::spec::{Fields, floats, number, repr};

/// A vertex whose share of a soft minimum is under this moves neither its value nor its slope.
const SHARE: f64 = 1e-11;

/// The least of `g`.
#[inline]
pub fn least(g: &[f64]) -> f64 {
    g.iter().fold(f64::INFINITY, |a, &b| a.min(b))
}

/// The smooth minimum of the values `g`: min - tau log(sum(exp(-(g - min) / tau))). `at(k)` is value `k` with its
/// derivatives.
#[inline(always)]
pub fn soft_least<S: Num>(g: &[f64], tau: f64, at: impl Fn(usize) -> S) -> S {
    let m = least(g);
    let far = -SHARE.ln() * tau;
    let mut sum = 0.0;
    let mut out = S::c(0.0);
    for (k, &v) in g.iter().enumerate() {
        if v - m < far {
            let w = (-(v - m) / tau).exp();
            sum += w;
            if S::DIFF {
                out.lean(&at(k), w);
            }
        }
    }
    out.chain(m - tau * sum.ln(), 1.0 / sum)
}

/// Where a set of skin touches: the mean of its places weighted by exp(-(g - min) / spread). `at(k)` gives value `k`
/// and its place.
#[inline(always)]
pub fn soft_place<S: Num>(g: &[f64], spread: f64, at: impl Fn(usize) -> (S, V3<S>)) -> V3<S> {
    soft_touch(g, spread, spread, at).1
}

/// [`soft_least`] and [`soft_place`] of the same set.
#[inline(always)]
pub fn soft_touch<S: Num>(g: &[f64], tau: f64, spread: f64, at: impl Fn(usize) -> (S, V3<S>)) -> (S, V3<S>) {
    let m = least(g);
    let far = -SHARE.ln() * tau.max(spread);
    let (mut sum, mut wide) = (0.0, 0.0);
    let mut low = S::c(0.0);
    let mut place = V3::<S>::c(DVec3::ZERO);
    let mut slope = S::c(0.0); // sum of w (p - place) dg, by coordinate below
    let mut lean = [S::c(0.0); 3];
    for (k, &v) in g.iter().enumerate() {
        if v - m < far {
            let (a, b) = ((-(v - m) / tau).exp(), (-(v - m) / spread).exp());
            let (gk, pk) = at(k);
            sum += a;
            wide += b;
            place.add_scaled(&pk, b);
            if S::DIFF {
                low.lean(&gk, a);
                slope.lean(&gk, b);
                let p = pk.v();
                for c in 0..3 {
                    lean[c].lean(&gk, b * p[c]);
                }
            }
        }
    }
    let mut p = place.times(1.0 / wide);
    if S::DIFF {
        let at = p.v();
        let k = -1.0 / (spread * wide);
        for (c, out) in [&mut p.x, &mut p.y, &mut p.z].into_iter().enumerate() {
            out.lean(&lean[c], k);
            out.lean(&slope, -k * at[c]);
        }
    }
    (low.chain(m - tau * sum.ln(), 1.0 / sum), p)
}

/// max(0, limit - g) / size for the vertices `idx` whose value `g` is under `limit`.
#[inline(always)]
pub fn keep_over<S: Num>(
    g: &[f64],
    idx: &[u32],
    limit: f64,
    size: f64,
    out: &mut impl Sink<S>,
    at: impl Fn(usize) -> S,
) {
    for &i in idx {
        let i = i as usize;
        if g[i] < limit {
            out.push((-at(i) + limit) * (1.0 / size));
        }
    }
}

/// The unit quaternion [w, x, y, z] of a rotation, from its largest diagonal term.
pub fn quat_of<S: Num>(m: &M3<S>) -> [S; 4] {
    let (a, b, c) = (m.x.x, m.y.y, m.z.z);
    let t = [(a + b + c).v(), a.v(), b.v(), c.v()];
    let k = (1..4).fold(0, |k, i| if t[i] > t[k] { i } else { k });
    // the off-diagonal sums and differences: (r21 - r12), (r02 - r20), (r10 - r01), and the sums
    let (d0, d1, d2) = (m.y.z - m.z.y, m.z.x - m.x.z, m.x.y - m.y.x);
    let (s0, s1, s2) = (m.y.z + m.z.y, m.z.x + m.x.z, m.x.y + m.y.x);
    let big = match k {
        0 => a + b + c,
        1 => a - b - c,
        2 => b - a - c,
        _ => c - a - b,
    } + 1.0;
    let s = big.at_least(1e-12).sqrt() * 2.0;
    let r = s.recip();
    let q = match k {
        0 => [s * 0.25, d0 * r, d1 * r, d2 * r],
        1 => [d0 * r, s * 0.25, s2 * r, s1 * r],
        2 => [d1 * r, s2 * r, s * 0.25, s0 * r],
        _ => [d2 * r, s1 * r, s0 * r, s * 0.25],
    };
    let n = (q[0].sq() + q[1].sq() + q[2].sq() + q[3].sq()).sqrt().recip();
    q.map(|c| c * n)
}

/// {joint: angle (deg, one decimal)}
pub fn angles(deg: &[f64]) -> Value {
    Value::Object(DOF.iter().zip(deg).map(|(k, v)| (k.to_string(), json!(py_round(*v, 1)))).collect())
}

/// `v` metres in millimetres, rounded.
pub fn mm(v: f64, digits: usize) -> f64 {
    py_round(v * 1e3, digits)
}


// ---------------------------------------------------------------- finger against finger
pub const CLASH_PAIRS: [(usize, usize); 5] =
    [(INDEX, MIDDLE), (MIDDLE, RING), (RING, LITTLE), (THUMB, INDEX), (THUMB, MIDDLE)];

/// Finger inside finger: the skin of one finger's three phalanges against the next one's, as capsules 0.92 of their
/// skin's radius.
pub struct Clash {
    /// (the skin's vertices from..to, the segment's first joint, its radius)
    rows: Vec<(usize, usize, usize, f64)>,
}

impl Clash {
    pub fn new(hd: &Hand, pairs: &[(usize, usize)]) -> Clash {
        let mut rows = Vec::new();
        for &(a, b) in pairs {
            // sorted by bone: a finger's skin is one stretch
            let from = hd.dom.partition_point(|&d| d < bone(a, 0));
            let to = hd.dom.partition_point(|&d| d < bone(a, 3));
            for j in 0..3 {
                rows.push((from, to, bone(b, j), 0.92 * hd.radius[bone(b, j)]));
            }
        }
        Clash { rows }
    }

    /// Calls `hit(vertex, segment, radius, distance)` for every vertex inside a segment.
    #[inline(always)]
    fn each(&self, t: &[DVec3; BONES], ws: &Work, mut hit: impl FnMut(usize, usize, f64, f64)) {
        const N: usize = 8;
        for &(from, to, b, r) in &self.rows {
            let (a, ab) = (t[b], t[b + 1] - t[b]);
            let k = 1.0 / ab.dot(ab).max(1e-12);
            let r2 = r * r;
            let mut i = from;
            while i < to {
                let n = N.min(to - i);
                let mut d2 = [f64::INFINITY; N];
                let (x, y, z) = (&ws.x[i..i + n], &ws.y[i..i + n], &ws.z[i..i + n]);
                for j in 0..n {
                    let (qx, qy, qz) = (x[j] - a.x, y[j] - a.y, z[j] - a.z);
                    let s = ((qx * ab.x + qy * ab.y + qz * ab.z) * k).max(0.0).min(1.0);
                    let (dx, dy, dz) = (qx - s * ab.x, qy - s * ab.y, qz - s * ab.z);
                    d2[j] = dx * dx + dy * dy + dz * dz;
                }
                if d2.iter().fold(f64::INFINITY, |m, &v| if v < m { v } else { m }) < r2 {
                    for (j, d) in d2.iter().enumerate() {
                        if *d < r2 {
                            hit(i + j, b, r, d.sqrt());
                        }
                    }
                }
                i += n;
            }
        }
    }

    /// Every depth over `size`, as residuals.
    #[inline(always)]
    pub fn residuals<S: Num>(&self, hd: &Hand, p: &Posed<S>, ws: &Work, size: f64, out: &mut impl Sink<S>) {
        let t: [DVec3; BONES] = std::array::from_fn(|i| p.t[i].v());
        self.each(&t, ws, |i, b, r, d| {
            if !S::DIFF {
                out.push(S::c((r - d) / size));
                return;
            }
            // the distance's slope: along the offset from the nearest point of the segment, which slides with its ends
            let ab = t[b + 1] - t[b];
            let s = ((ws.p(i) - t[b]).dot(ab) / ab.dot(ab).max(1e-12)).clamp(0.0, 1.0);
            let n = (ws.p(i) - t[b] - ab * s) / d.max(1e-12);
            let q = hd.vert(p, i);
            let mut g = q.dotc(n);
            g.lean(&p.t[b].dotc(n), -(1.0 - s));
            g.lean(&p.t[b + 1].dotc(n), -s);
            out.push(g.chain((r - d) / size, -1.0 / size));
        });
    }

    /// The deepest (m).
    pub fn deepest(&self, p: &Posed<f64>, ws: &Work) -> f64 {
        let t: [DVec3; BONES] = std::array::from_fn(|i| p.t[i].v());
        let mut most = 0.0f64;
        self.each(&t, ws, |_, _, r, d| most = most.max(r - d));
        most
    }
}

// ---------------------------------------------------------------- where an elbow can be
const ELBOW_DOWN: f64 = 0.05; // m: an allowed elbow is at least this far below its shoulder, and not inward of it

fn elbow_cos<S: Num>(c: S, a: f64, b: f64) -> S {
    ((c.sq() + (a * a - b * b)) * (c * (2.0 * a)).recip()).clip(-1.0, 1.0)
}

/// a (k u + sqrt(1 - k^2) v) from the shoulder.
fn elbow_from<S: Num>(s: DVec3, a: f64, k: S, u: &V3<S>, v: &V3<S>) -> V3<S> {
    let sn = (-k.sq() + 1.0).at_least(0.0).sqrt();
    (u.scale(k) + v.scale(sn)).times(a).plus(s)
}

/// The elbow an arm IK with the pole target `pole` gives the arm: in the plane of the shoulder, the wrist and the pole,
/// on the pole's side; the straight arm's when the wrist is out of reach.
pub fn pole_elbow<S: Num>(s: DVec3, w: &V3<S>, a: f64, b: f64, pole: DVec3) -> V3<S> {
    let sw = w.plus(-s);
    let c = sw.norm();
    if c.v() < 1e-9 {
        return V3::c(s);
    }
    let u = sw.scale(c.recip());
    if c.v() >= a + b {
        return u.times(a).plus(s);
    }
    let q = V3::c(pole - s).perp(&u);
    let v = if q.v().length() > 1e-9 { q.unit() } else { u.cross(&V3::c(DVec3::Z)).unit() };
    elbow_from(s, a, elbow_cos(c, a, b), &u, &v)
}

/// The allowed elbows: `step` degrees apart round the shoulder-wrist line, those not inward of the shoulder (along
/// `out`) and below it (along `up`).
struct Elbows<'a, S> {
    s: DVec3,
    a: f64,
    u: V3<S>,
    /// None: the wrist is out of reach, the arm straight.
    round: Option<(S, V3<S>, V3<S>)>,
    table: &'a [(f64, f64)],
}

impl<'a, S: Num> Elbows<'a, S> {
    fn new(m: &'a ArmSpec, w: &V3<S>) -> Option<Self> {
        let sw = w.plus(-m.shoulder);
        let c = sw.norm();
        if c.v() < 1e-6 {
            return None;
        }
        let u = sw.scale(c.recip());
        let round = (c.v() < m.a + m.b).then(|| {
            let mut p = u.cross(&V3::c(m.up));
            if p.v().length() < 1e-6 {
                p = u.cross(&V3::c(m.out));
            }
            let p = p.unit();
            (elbow_cos(c, m.a, m.b), p, u.cross(&p))
        });
        Some(Elbows { s: m.shoulder, a: m.a, u, round, table: &m.table })
    }
    fn len(&self) -> usize {
        if self.round.is_some() { self.table.len() } else { 1 }
    }
    fn at(&self, i: usize) -> V3<S> {
        match &self.round {
            None => self.u.times(self.a).plus(self.s),
            Some((k, p, q)) => {
                let (sn, cs) = self.table[i];
                let mut v = p.times(cs);
                v.add_scaled(q, sn);
                elbow_from(self.s, self.a, *k, &self.u, &v)
            }
        }
    }
}

fn bend_deg<S: Num>(e: &V3<S>, w: &V3<S>, dir: &V3<S>) -> S {
    (*w - *e).unit().dot(dir).acos_deg()
}

// ---------------------------------------------------------------- the arm that carries a grip
// A grip the fingers can hold is not yet one the arm can bring the hand to: the wrist must be within the arm's reach,
// the forearm should meet the hand without a sharp bend, and it must not pass through the prop. With a `pole` the elbow
// is the one the arm IK makes; else it is chosen among the allowed ones as the one whose forearm clears the `avoid`
// points, bends least past `free` degrees and hangs lowest; the build then puts the pole where that elbow points.
pub const ARM_REACH: f64 = 0.96; // the wrist stays within this share of the arm's length of the shoulder
const ARM_FORE_R: f64 = 0.028; // m: the forearm's radius (a sleeve) against the `avoid` points
const ARM_CLIP: f64 = 0.004; // m of forearm inside the prop per residual unit
const ARM_LOW: f64 = 0.3; // the elbow choice: an elbow raised by the whole upper arm costs this much
const ARM_STEP: f64 = 6.0; // deg: the allowed elbows are sampled this far apart

pub struct ArmSpec {
    pub shoulder: DVec3,
    pub a: f64,
    pub b: f64,
    pole: Option<DVec3>,
    up: DVec3,
    out: DVec3,
    fore_r: f64,
    avoid: Option<[Vec<f64>; 3]>,
    /// (sine, cosine) of every elbow angle tried.
    table: Vec<(f64, f64)>,
}

fn table(step: f64) -> Vec<(f64, f64)> {
    (0..(360.0 / step) as usize).map(|i| (i as f64 * step).to_radians().sin_cos()).collect()
}

fn arm_vec(v: &Value, key: &str) -> Result<DVec3> {
    match floats(v) {
        Ok(a) if a.len() == 3 && a.iter().all(|c| c.is_finite()) => Ok(DVec3::from_slice(&a)),
        _ => bail!("arm {key} must be [x, y, z], got {}", repr(v)),
    }
}

impl ArmSpec {
    /// The arm of a grip as the build gives it (the grip's frame, metres).
    pub fn new(v: &Value) -> Result<ArmSpec> {
        let Some(m) = v.as_object() else {
            bail!("arm is {{shoulder, a, b, pole}} or {{shoulder, a, b, up, out[, avoid, fore_r]}} in the grip frame")
        };
        let known = ["shoulder", "a", "b", "pole", "up", "out", "avoid", "fore_r"];
        let unknown: Vec<&String> = m.keys().filter(|k| !known.contains(&k.as_str())).collect();
        ensure!(
            unknown.is_empty(),
            "unknown arm keys {} (have shoulder, a, b, pole, up, out, avoid, fore_r)",
            mk_base::pyjson::sorted(unknown)
        );
        let need = |k: &str| m.get(k).ok_or_else(|| anyhow::anyhow!("arm needs shoulder, a and b ('{k}')"));
        let (a, b) = (number(need("a")?)?, number(need("b")?)?);
        let shoulder = arm_vec(need("shoulder")?, "shoulder")?;
        let fore_r = m.field("fore_r").map(number).transpose()?.unwrap_or(ARM_FORE_R);
        ensure!(a > 0.0 && b > 0.0 && (a + b).is_finite(), "arm: a and b are positive lengths (m)");
        let (mut pole, mut up, mut out) = (None, DVec3::ZERO, DVec3::ZERO);
        if let Some(p) = m.field("pole") {
            pole = Some(arm_vec(p, "pole")?);
        } else if let (Some(u), Some(o)) = (m.field("up"), m.field("out")) {
            (up, out) = (unit(arm_vec(u, "up")?), unit(arm_vec(o, "out")?));
        } else {
            bail!("arm needs pole (the IK's elbow) or up and out (an elbow chosen among the allowed ones)");
        }
        let avoid = match m.field("avoid") {
            None => None,
            Some(v) => {
                let p = floats(v)?;
                ensure!(
                    p.len() % 3 == 0 && p.iter().all(|c| c.is_finite()),
                    "arm avoid is a list of [x, y, z] points"
                );
                Some(std::array::from_fn(|c| p.iter().skip(c).step_by(3).copied().collect()))
            }
        };
        Ok(ArmSpec { shoulder, a, b, pole, up, out, fore_r, avoid, table: table(ARM_STEP) })
    }

    /// The arm of a wheel's grip: its wrist is only kept straight on the best elbow, sampled every 3 degrees.
    pub fn free(shoulder: DVec3, a: f64, b: f64, up: DVec3, out: DVec3) -> ArmSpec {
        ArmSpec { shoulder, a, b, pole: None, up, out, fore_r: ARM_FORE_R, avoid: None, table: table(3.0) }
    }

    /// Degrees of the straightest wrist the allowed elbows give, None when none is allowed.
    pub fn least_bend<S: Num>(&self, w: &V3<S>, dir: &V3<S>) -> Option<S> {
        let (wv, dv) = (V3::<f64>::c(w.v()), V3::<f64>::c(dir.v()));
        let e = Elbows::new(self, &wv)?;
        let mut best: Option<(f64, usize)> = None;
        for i in 0..e.len() {
            let at = e.at(i);
            if self.allowed(at.v()) {
                let b = bend_deg(&at, &wv, &dv);
                if best.is_none_or(|x| b < x.0) {
                    best = Some((b, i));
                }
            }
        }
        let (b, i) = best?;
        Some(if S::DIFF { bend_deg(&Elbows::new(self, w)?.at(i), w, dir) } else { S::c(b) })
    }

    fn allowed(&self, e: DVec3) -> bool {
        let d = e - self.shoulder;
        d.dot(self.out) >= 0.0 && d.dot(self.up) <= -ELBOW_DOWN
    }

    /// (distance from the forearm e -> w to the nearest `avoid` point less its radius, that point).
    fn clear(&self, e: DVec3, w: DVec3) -> Option<(f64, usize)> {
        let [x, y, z] = self.avoid.as_ref()?;
        let ab = w - e;
        let k = 1.0 / ab.dot(ab).max(1e-12);
        let mut best = (f64::INFINITY, 0);
        const N: usize = 16;
        for (c, ((x, y), z)) in x.chunks(N).zip(y.chunks(N)).zip(z.chunks(N)).enumerate() {
            let mut d2 = [f64::INFINITY; N];
            for (((d, x), y), z) in d2.iter_mut().zip(x).zip(y).zip(z) {
                let (qx, qy, qz) = (x - e.x, y - e.y, z - e.z);
                let t = ((qx * ab.x + qy * ab.y + qz * ab.z) * k).max(0.0).min(1.0);
                let (dx, dy, dz) = (qx - t * ab.x, qy - t * ab.y, qz - t * ab.z);
                *d = dx * dx + dy * dy + dz * dz;
            }
            if d2.iter().fold(f64::INFINITY, |m, &v| if v < m { v } else { m }) < best.0 {
                for (j, d) in d2.iter().enumerate() {
                    if *d < best.0 {
                        best = (*d, c * N + j);
                    }
                }
            }
        }
        best.0.is_finite().then(|| (best.0.sqrt() - self.fore_r, best.1))
    }
}

pub struct Arm {
    pub m: ArmSpec,
    /// The bend (deg) a wrist makes at no cost, and the degrees past it per residual unit.
    free: f64,
    sigma: f64,
}

pub struct Placed<S> {
    pub elbow: Option<V3<S>>,
    pub bend: S,
    pub clear: Option<S>,
    pub reach: S,
}

impl Arm {
    pub fn new(spec: &Value, free: f64, sigma: f64) -> Result<Arm> {
        Ok(Arm { m: ArmSpec::new(spec)?, free, sigma })
    }

    /// The arm for the wrist's head `w` and the hand's direction (wrist to middle knuckle) in the grip's frame.
    pub fn place<S: Num>(&self, w: &V3<S>, dir: &V3<S>) -> Placed<S> {
        let m = &self.m;
        let reach = w.plus(-m.shoulder).norm() * (1.0 / (m.a + m.b));
        let elbow = match m.pole {
            Some(p) => Some(pole_elbow(m.shoulder, w, m.a, m.b, p)),
            None => self.choose(w.v(), dir.v()).and_then(|i| Some(Elbows::new(m, w)?.at(i))),
        };
        let Some(e) = elbow else {
            return Placed { elbow: None, bend: S::c(90.0), clear: None, reach };
        };
        let clear = m.clear(e.v(), w.v()).map(|(_, i)| {
            let [x, y, z] = m.avoid.as_ref().unwrap();
            let q = V3::<S>::c(DVec3::new(x[i], y[i], z[i])) - e;
            let ab = *w - e;
            let t = (q.dot(&ab) * ab.dot(&ab).at_least(1e-12).recip()).clip(0.0, 1.0);
            (q - ab.scale(t)).norm() - m.fore_r
        });
        Placed { bend: bend_deg(&e, w, dir), elbow: Some(e), clear, reach }
    }

    /// The allowed elbow that costs least.
    fn choose(&self, w: DVec3, dir: DVec3) -> Option<usize> {
        let m = &self.m;
        let (wv, dv) = (V3::<f64>::c(w), V3::<f64>::c(dir));
        let all = Elbows::new(m, &wv)?;
        // a forearm's clearance only adds to its cost: looked up for the elbows that could still win
        let mut cost = [(f64::INFINITY, 0usize); (360.0 / ARM_STEP) as usize];
        let mut n = 0;
        for i in 0..all.len() {
            let e = all.at(i);
            if m.allowed(e.v()) {
                let low = ARM_LOW * ((e.v() - m.shoulder).dot(m.up) + m.a) / m.a;
                cost[n] = ((bend_deg(&e, &wv, &dv) - self.free).max(0.0) / self.sigma + low, i);
                n += 1;
            }
        }
        let cost = &mut cost[..n];
        cost.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut best: Option<(f64, usize)> = None;
        for &(c, i) in cost.iter() {
            if best.is_some_and(|b| b.0 < c) {
                break;
            }
            let inside = m.clear(all.at(i).v(), w).map_or(0.0, |(d, _)| (-d).max(0.0) / ARM_CLIP);
            let c = c + inside;
            if best.is_none_or(|b| c < b.0 || (c == b.0 && i < b.1)) {
                best = Some((c, i));
            }
        }
        best.map(|b| b.1)
    }

    /// The bend past `free`, the forearm inside the prop, the wrist past [`ARM_REACH`].
    pub fn residuals<S: Num>(&self, w: &V3<S>, dir: &V3<S>, out: &mut impl Sink<S>) {
        let q = self.place(w, dir);
        out.push((q.bend - self.free).hinge() * (1.0 / self.sigma));
        if let Some(c) = q.clear {
            out.push((-c).hinge() * (1.0 / ARM_CLIP));
        }
        out.push((q.reach - ARM_REACH).hinge() * (1.0 / 0.01));
    }

    pub fn report(&self, w: DVec3, dir: DVec3, out: &mut serde_json::Map<String, Value>) {
        let q = self.place(&V3::<f64>::c(w), &V3::c(dir));
        out.insert("wrist_bend_deg".into(), json!(py_round(q.bend, 1)));
        out.insert("reach".into(), json!(py_round(q.reach, 3)));
        out.insert("elbow".into(), json!(q.elbow.map(|e| e.v().to_array().map(|v| py_round(v, 4)))));
        out.insert("elbow_from".into(), json!(if self.m.pole.is_some() { "pole" } else { "chosen" }));
        if let Some(c) = q.clear {
            out.insert("forearm_clear_mm".into(), json!(mm(c, 1)));
        }
    }
}

/// The wrist's head and the hand's direction (wrist to middle knuckle) in the frame of axes `r` at `p`.
#[inline(always)]
pub fn wrist<S: Num>(hd: &Hand, p: &Posed<S>) -> (V3<S>, V3<S>) {
    (p.t[0], p.m[0].mulc(hd.along))
}

/// Axes as columns, from a row-major 3x3.
pub fn rows(v: &[f64]) -> DMat3 {
    DMat3::from_cols_slice(v).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_chosen_elbow_hangs_low_until_the_prop_is_in_the_forearms_way() {
        let (s, w) = (DVec3::new(0.0, 0.0, 0.40), DVec3::new(0.05, -0.20, 0.10));
        let dir = V3::<f64>::c(DVec3::new(0.0, -0.6, -0.8));
        let mut spec = json!({"shoulder": s.to_array(), "a": 0.25, "b": 0.20, "up": [0, 0, 1], "out": [1, 0, 0]});
        // every bend is free: only height counts
        let place = |spec: &Value| Arm::new(spec, 90.0, 8.0).unwrap().place(&V3::c(w), &dir);
        let open = place(&spec).elbow.unwrap().v();
        assert!(((open - s).length() - 0.25).abs() < 1e-12 && ((open - w).length() - 0.20).abs() < 1e-12);
        let mid = 0.5 * (open + w);
        spec["avoid"] = json!([[mid.x, mid.y, mid.z], [mid.x + 0.01, mid.y, mid.z], [mid.x, mid.y, mid.z - 0.01]]);
        let walled = place(&spec);
        assert!(walled.clear.unwrap() >= 0.0 && walled.elbow.unwrap().z > open.z);
    }
}
