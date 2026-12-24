//! Grip style `pen`: the lateral tripod, and the way a writing hand holds the pen over its paper.
//!
//! Looking down the barrel from the cap: the index pad on top (about 1 o'clock) 18-27 mm from the nib, the radial side
//! of the middle finger's last phalanx underneath (about 5 o'clock) 10-22 mm, the thumb pad on the radial side (about 9
//! o'clock) 28-55 mm. Each contact is the pad half of that phalanx (a smooth minimum over its vertices) against its slot
//! on the barrel's surface. The barrel crosses the thumb-index web on its dorsal side and rests on the web's skin; the
//! ring and little fingers curl; no hand vertex is inside the pen, no finger inside another; joint angles stay near
//! measured tripod priors. "Clock": direction around the barrel in the (top, thumb side) basis, 0 = top, +90 = thumb
//! side, 180 = underneath.
//!
//! The unknowns are 15 finger parameters, the pen's position (mm along the hand's along / radial / ventral axes, so the
//! problem does not depend on how the hand is placed or mirrored) and orientation (deg) relative to a design start,
//! then, with a writing posture, the hand's rotation in the world (a rotation vector, rad). Every start puts the fingers
//! onto the designed barrel (the pen pinned: a reach that may pass through it, then with walls), then moves fingers and
//! pen together; the best start is turned to write and solved again with everything.

use anyhow::{Result, anyhow, ensure};
use glam::{DMat3, DVec3};
use mk_base::np::{interp1, py_round};
use mk_base::rng::Rng;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::ad::{M3, Num, V3, about, rotvec};
use super::hand::{BONES, Hand, INDEX, MIDDLE, Posed, THUMB, Work, bone, mat_to_quat, perp, unit};
use super::lsq::{Limits, Problem, Scale, Sink, Solved, shaken, trf};
use super::shared::{CLASH_PAIRS, Clash, least, mm, soft_least, soft_place};
use super::spec::{Fields, Refusal, count, floats, keywords, limits, mean_point, number, vec3};
use super::{Answer, best};

/// Slot: (clock deg, from, to along the barrel from the nib, m), in the order index, thumb, middle.
const SLOTS: [[f64; 3]; 3] = [[-20.0, 0.018, 0.027], [100.0, 0.028, 0.055], [-140.0, 0.010, 0.022]];
const SLOT_NAMES: [&str; 3] = ["index", "thumb", "middle"];
const NAMES: [&str; 15] = [
    "i_mcp", "i_pip", "i_dip", "i_spr", "m_mcp", "m_pip", "m_dip", "m_spr", "r_curl", "l_curl", "t_palmar_abd",
    "t_radial_abd", "t_roll", "t_mcp", "t_ip",
];
// priors: the dynamic tripod as measured on writers (index MCP/PIP/DIP about 45/35/5, middle tucked under it 55/60/25,
// thumb swung away from the palm and rolled so its pad turns toward the fingers); bounds keep out hooks and fists
const PRIOR: [f64; 15] = [45., 35., 5., 2., 55., 60., 25., 0., 1., 1., 35., 0., -20., 10., 20.];
const SIGMA: [f64; 15] = [12., 15., 10., 6., 12., 15., 12., 6., 0.15, 0.15, 15., 15., 25., 12., 15.];
const LO: [f64; N] = [
    15., 10., -20., -12., 25., 30., 0., -12., 0.6, 0.6, 0., -35., -80., -10., -20., -80., -80., -80., -80., -80., -4.,
    -4., -4.,
];
const HI: [f64; N] = [
    70., 70., 30., 15., 80., 90., 45., 12., 1.3, 1.3, 70., 35., 40., 45., 60., 80., 80., 80., 80., 80., 4., 4., 4.,
];
const N: usize = 23;
/// How tightly the joint bends asked for (`curls`) hold.
const CURL_SIGMA: f64 = 5.0;
/// Ring and little finger at curl 1: mcp, pip, dip (deg).
const RING_CURL: [f64; 3] = [55.0, 80.0, 40.0];
const LITTLE_CURL: [f64; 3] = [60.0, 85.0, 42.0];

/// r(t): the barrel's radius at distance t from the nib (m).
enum Barrel {
    /// A cylinder of this radius with a conical tip of this length (0.15 of the radius at the nib).
    Cone(f64, f64),
    /// Straight between (t, r) points, flat beyond them.
    Profile(Vec<f64>, Vec<f64>),
}

impl Barrel {
    fn new(radius: &Value, tip: Option<&Value>) -> Result<Barrel> {
        if radius.is_number() {
            let r = number(radius)?;
            let tip = tip.map(number).transpose()?.filter(|t| *t != 0.0);
            return Ok(Barrel::Cone(r, tip.unwrap_or(3.0 * r)));
        }
        let a = floats(radius)?;
        ensure!(!a.is_empty() && a.len() % 2 == 0, "a pen's radius is a number or [[distance from the nib, radius], ...]");
        let mut p: Vec<(f64, f64)> = a.chunks(2).map(|c| (c[0], c[1])).collect();
        p.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(Barrel::Profile(p.iter().map(|c| c.0).collect(), p.iter().map(|c| c.1).collect()))
    }

    #[inline(always)]
    fn r(&self, t: f64) -> f64 {
        match self {
            Barrel::Cone(r, tip) => r * (t / tip).max(0.15).min(1.0),
            Barrel::Profile(x, y) => interp1(t, x, y),
        }
    }

    #[inline(always)]
    fn at<S: Num>(&self, t: S) -> S {
        let v = t.v();
        let slope = match self {
            _ if !S::DIFF => 0.0,
            Barrel::Cone(r, tip) => if v / tip >= 0.15 && v < *tip { r / tip } else { 0.0 },
            Barrel::Profile(x, y) => match x.partition_point(|&k| k <= v) {
                0 => 0.0,
                i if i == x.len() => 0.0,
                i => (y[i] - y[i - 1]) / (x[i] - x[i - 1]),
            },
        };
        t.chain(self.r(v), slope)
    }
}

struct Pen<'a> {
    hd: &'a Hand,
    length: f64,
    barrel: Barrel,
    slots: [[f64; 3]; 3],
    prior: [f64; 15],
    sigma: [f64; 15],
    lo: [f64; N],
    hi: [f64; N],
    scale: [f64; N],
    pads: [Vec<u32>; 3],
    u0: DVec3,
    p0: DVec3,
    e1: DVec3,
    e2: DVec3,
    web_a: DVec3,
    web_b: DVec3,
    web_up: DVec3,
    web: Vec<u32>,
    clash: Clash,
    /// The vertices of the hand's own skin (they come first).
    own: usize,
    posture: Option<Posture>,
}

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Stage {
    /// The pads on their slots, the web and the priors: fingers may pass through the barrel on the way.
    Reach,
    /// No hand inside the pen, no finger inside another.
    Grip,
    /// The writing posture too.
    All,
}

/// The pen and the hand at some unknowns.
struct State<S> {
    posed: Posed<S>,
    p: V3<S>,
    u: V3<S>,
    top: V3<S>,
    side: V3<S>,
}

impl<'a> Pen<'a> {
    fn new(hd: &'a Hand, prop: &Map<String, Value>, params: &Map<String, Value>) -> Result<Self> {
        let (Some(length), Some(radius)) = (prop.get("length"), prop.get("radius")) else {
            return Err(anyhow!("a pen prop needs 'length' and 'radius'"));
        };
        let mut slots = SLOTS;
        if let Some(m) = params.field("slots").and_then(|v| v.as_object()) {
            for (k, v) in m {
                let a = floats(v)?;
                ensure!(a.len() == 3, "a pen slot is (clock deg, from m, to m)");
                if let Some(i) = SLOT_NAMES.iter().position(|n| n == k) {
                    slots[i] = [a[0], a[1], a[2]];
                }
            }
        }
        let (mut prior, mut sigma, mut lo, mut hi) = (PRIOR, SIGMA, LO, HI);
        if let Some(m) = params.field("curls").and_then(|v| v.as_object()) {
            for (k, v) in m {
                // the bends asked for: the priors there, held tighter, in bounds
                let at: &[usize] = match k.as_str() {
                    "index" => &[0, 1, 2],
                    "middle" => &[4, 5, 6],
                    "thumb" => &[13, 14],
                    _ => return Err(Refusal("KeyError", format!("'{k}'")).into()),
                };
                let a = floats(v)?;
                ensure!(a.len() == at.len(), "curls of the {k} are {} joint bends (deg)", at.len());
                for (&i, &v) in at.iter().zip(&a) {
                    (prior[i], sigma[i]) = (v, CURL_SIGMA);
                    lo[i] = lo[i].min(v - 2.0 * CURL_SIGMA);
                    hi[i] = hi[i].max(v + 2.0 * CURL_SIGMA);
                }
            }
        }
        let mut scale = [20.0; N];
        scale[..15].copy_from_slice(&SIGMA);
        scale[20..].fill(0.3);
        let h = |f: usize, j: usize| hd.h[bone(f, j)];
        let pads = [
            hd.surface(bone(INDEX, 2), hd.ventral, 0.15, 0.92)?,
            hd.surface(bone(THUMB, 2), hd.pad_t, 0.20, 0.92)?,
            hd.surface(bone(MIDDLE, 2), hd.radial, 0.0, 0.80)?,
        ];
        ensure!(pads.iter().all(|p| !p.is_empty()), "the hand model has no skin on a finger pad the pen touches");
        // the pen's start, by design: the index arched along the top of the barrel, its pad ahead of and below the
        // knuckle; the barrel leaving over the thumb-index web
        let pinch = h(INDEX, 0) + 0.028 * hd.along + 0.049 * hd.ventral + 0.002 * hd.radial;
        let wl = h(INDEX, 0) - h(THUMB, 1);
        let web0 = h(THUMB, 1) + 0.45 * wl + 0.016 * unit(perp(hd.dorsal, unit(wl)));
        let u0 = unit(web0 - pinch);
        let e1 = unit(u0.cross(hd.dorsal));
        // the first web space: skin of the index base, thumb base and palm within 16 mm of the line from the thumb's MCP
        // joint to the index knuckle (both stay put when the fingers bend). The barrel crosses that line between the two
        // joints, on its dorsal side: it leaves the hand between thumb and index, not over the palm or the knuckles
        let (web_a, web_b) = (h(THUMB, 1), h(INDEX, 0));
        let ab = web_b - web_a;
        let near = |v: DVec3| (v - (web_a + ab * ((v - web_a).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0))).length() < 0.016;
        let base = [bone(INDEX, 0), bone(THUMB, 0), bone(THUMB, 1), 0];
        let web = hd.pick(|i| base.contains(&hd.dom[i]) && near(hd.v[i]));
        ensure!(!web.is_empty(), "the hand model has no skin between the thumb and the index finger");
        Ok(Pen {
            hd,
            length: number(length)?,
            barrel: Barrel::new(radius, prop.field("tip"))?,
            slots,
            prior,
            sigma,
            lo,
            hi,
            scale,
            pads,
            u0,
            p0: pinch - u0 * 0.022,
            e1,
            e2: unit(u0.cross(e1)),
            web_a,
            web_b,
            web_up: unit(perp(hd.dorsal, unit(ab))),
            web,
            clash: Clash::new(hd, &CLASH_PAIRS),
            own: hd.dom.partition_point(|&d| d < BONES),
            posture: params.field("posture").map(|p| Posture::new(hd, p)).transpose()?,
        })
    }

    fn degrees<S: Num>(&self, x: &[S; N]) -> [S; 21] {
        let c = S::c;
        let mut d = [c(0.0); 21];
        d[..8].copy_from_slice(&x[..8]);
        for (at, curl, x, spread) in [(8, RING_CURL, x[8], -3.0), (12, LITTLE_CURL, x[9], -6.0)] {
            (0..3).for_each(|j| d[at + j] = x * curl[j]);
            d[at + 3] = c(spread);
        }
        d[16..].copy_from_slice(&x[10..15]);
        d
    }

    /// The hand and the pen at `x`; the skin's distance to the barrel (`ws.gap`) and its place along it (`ws.more`).
    fn state<S: Num>(&self, x: &[S; N], ws: &mut Work) -> State<S> {
        let hd = self.hd;
        let posed = hd.pose(&self.degrees(x), None);
        hd.skin(&posed, ws);
        // e1 = u0 x dorsal turns like a cross product (it mirrors with the same angle); e2 = u0 x e1 is a plain vector,
        // so a mirrored hand turns about it the other way
        let r = about(self.e1, x[18] * 1f64.to_radians());
        let u = r.mulv(&about(self.e2, x[19] * (hd.chir * 1f64.to_radians())).mulc(self.u0)).unit();
        let mut p = V3::<S>::c(self.p0);
        for (a, x) in [(hd.along, x[15]), (hd.radial, x[16]), (hd.ventral, x[17])] {
            p.x.add_scaled(&x, 1e-3 * a.x);
            p.y.add_scaled(&x, 1e-3 * a.y);
            p.z.add_scaled(&x, 1e-3 * a.z);
        }
        let top = V3::c(hd.dorsal).perp(&u).unit(); // toward the back of the hand
        let mut side = u.cross(&top);
        if side.v().dot(hd.radial) < 0.0 {
            side = side.times(-1.0);
        }
        let (pv, uv) = (p.v(), u.v());
        let n = hd.v.len();
        let (px, py, pz) = (&ws.x[..n], &ws.y[..n], &ws.z[..n]);
        let (gap, at) = (&mut ws.gap[..n], &mut ws.more[..n]);
        for i in 0..n {
            let (x, y, z) = (px[i] - pv.x, py[i] - pv.y, pz[i] - pv.z);
            let t = x * uv.x + y * uv.y + z * uv.z;
            let c = t.max(0.0).min(self.length);
            let (x, y, z) = (x - c * uv.x, y - c * uv.y, z - c * uv.z);
            at[i] = t;
            gap[i] = (x * x + y * y + z * z).sqrt().max(1e-9);
        }
        for i in 0..n {
            gap[i] -= self.barrel.r(at[i].max(0.0).min(self.length));
        }
        State { posed, p, u, top, side }
    }

    /// (the place along the pen, the distance to its surface) of a point.
    #[inline(always)]
    fn gap_at<S: Num>(&self, s: &State<S>, q: &V3<S>) -> (S, S) {
        let rel = *q - s.p;
        let t = rel.dot(&s.u);
        let c = t.clip(0.0, self.length);
        (t, (rel - s.u.scale(c)).norm().at_least(1e-9) - self.barrel.at(c))
    }

    /// The smooth distance of pad `k` to its slot's stretch of the barrel's surface (one basin a finger, so each keeps
    /// its side of the barrel).
    fn slot<S: Num>(&self, k: usize, s: &State<S>, ws: &mut Work) -> S {
        let [deg, t0, t1] = self.slots[k];
        let (sn, cs) = deg.to_radians().sin_cos();
        let dir = s.top.times(cs) + s.side.times(sn);
        let (p, u, d) = (s.p.v(), s.u.v(), dir.v());
        let idx = &self.pads[k];
        for (j, &i) in idx.iter().enumerate() {
            let q = ws.p(i as usize) - p;
            let t = q.dot(u).clamp(t0, t1);
            ws.set[j] = (q - u * t - d * self.barrel.r(t)).length();
        }
        soft_least(&ws.set[..idx.len()], 0.001, |j| {
            let q = self.hd.vert(&s.posed, idx[j] as usize) - s.p;
            let t = q.dot(&s.u).clip(t0, t1);
            (q - s.u.scale(t) - dir.scale(self.barrel.at(t))).norm()
        })
    }

    fn pad_gap<S: Num>(&self, k: usize, s: &State<S>, ws: &mut Work) -> S {
        let idx = &self.pads[k];
        for (j, &i) in idx.iter().enumerate() {
            ws.set[j] = ws.gap[i as usize];
        }
        soft_least(&ws.set[..idx.len()], 0.0004, |j| self.gap_at(s, &self.hd.vert(&s.posed, idx[j] as usize)).1)
    }

    /// The smooth distance of the web's skin to the barrel, 55 to 110 mm from the nib.
    fn web_gap<S: Num>(&self, s: &State<S>, ws: &mut Work) -> S {
        for (j, &i) in self.web.iter().enumerate() {
            let t = ws.more[i as usize];
            ws.set[j] = ws.gap[i as usize] + 2.0 * (0.055 - t).max(0.0) + 2.0 * (t - 0.110).max(0.0);
        }
        soft_least(&ws.set[..self.web.len()], 0.0005, |j| {
            let (t, g) = self.gap_at(s, &self.hd.vert(&s.posed, self.web[j] as usize));
            g + (-t + 0.055).hinge() * 2.0 + (t - 0.110).hinge() * 2.0
        })
    }

    /// Where the pen's axis passes the web's line: (t along the pen, s along thumb MCP to index MCP, how dorsal the
    /// axis lies from the line).
    fn web_cross<S: Num>(&self, s: &State<S>) -> [S; 3] {
        let d = self.web_b - self.web_a;
        let r = s.p.plus(-self.web_a);
        let (b, c, e, f) = (s.u.dotc(d), d.dot(d), s.u.dot(&r), r.dotc(d));
        let den = (-b.sq() + c).recip();
        let t = (b * f - e * c) * den;
        let at = (f - b * e) * den;
        let off = r + s.u.scale(t) - V3::new(at * d.x, at * d.y, at * d.z);
        [t, at, off.unit().dotc(self.web_up)]
    }

    fn terms<S: Num>(&self, x: &[S; N], stage: Stage, ws: &mut Work, out: &mut impl Sink<S>) {
        let s = self.state(x, ws);
        for k in 0..3 {
            out.push(self.slot(k, &s, ws) * (1.0 / 0.0006));
            out.push((self.pad_gap(k, &s, ws) - 0.0002) * (1.0 / 0.0006));
        }
        let [wt, wa, up] = self.web_cross(&s);
        out.push((self.web_gap(&s, ws) - 0.0010) * (1.0 / 0.0006));
        out.push((-wa + 0.2).hinge() * (1.0 / 0.08));
        out.push((wa - 0.9).hinge() * (1.0 / 0.08));
        out.push((-up + 0.6).hinge() * (1.0 / 0.15));
        out.push((-wt + 0.055).hinge() * (1.0 / 0.005));
        out.push((wt - 0.110).hinge() * (1.0 / 0.005));
        for i in 0..15 {
            out.push((x[i] - self.prior[i]) * (0.5 / self.sigma[i]));
        }
        if stage == Stage::Reach {
            return;
        }
        for i in 0..self.hd.v.len() {
            if ws.gap[i] < 0.0008 && ws.more[i] > -0.002 && ws.more[i] < self.length {
                out.push((-self.gap_at(&s, &self.hd.vert(&s.posed, i)).1 + 0.0008) * (1.0 / 0.0002));
            }
        }
        self.clash.residuals(self.hd, &s.posed, ws, 0.0004, out);
        if let (Stage::All, Some(post)) = (stage, &self.posture) {
            let g = rotvec(&V3::new(x[20], x[21], x[22]));
            let w = post.writing(self, &g, &s.p, &s.u, ws, |i| self.hd.vert(&s.posed, i));
            post.terms(&w, out);
            let n = g.tmulc(post.up);
            for i in 0..self.own {
                if ws.set[i] < 0.0 {
                    out.push(-((self.hd.vert(&s.posed, i) - s.p).dot(&n) + post.lift()) * (1.0 / 0.0003));
                }
            }
        }
    }

    // ---- solving
    fn grip_seed(&self, seed: u64, nfev: &[usize; 4]) -> (f64, Vec<f64>) {
        let mut ws = self.hd.work();
        let mut rng = Rng::new(seed);
        let mut z: Vec<f64> = (0..15)
            .map(|i| {
                let v = self.prior[i] + if seed > 0 { rng.normal(0.0, 0.35) * self.sigma[i] } else { 0.0 };
                v.clamp(self.lo[i] + 1e-6, self.hi[i] - 1e-6)
            })
            .collect();
        let limits = |n: usize, max_nfev: usize| Limits {
            lo: &self.lo[..n],
            hi: &self.hi[..n],
            scale: Scale::Fixed(&self.scale[..n]),
            max_nfev,
            ftol: 1e-8,
            xtol: 1e-12,
        };
        for (stage, n) in [(Stage::Reach, nfev[0]), (Stage::Grip, nfev[1])] {
            z = trf::<16>(&At(self, stage), &z, &mut ws, limits(15, n)).x;
        }
        z.resize(20, 0.0);
        let r = trf::<20>(&At(self, Stage::Grip), &z, &mut ws, limits(20, nfev[2]));
        (r.cost, r.x)
    }

    /// The hand's rotation in the world (a rotation vector) that best meets the writing posture, the grip held.
    fn orientation(&self, x: &[f64; N], starts: usize) -> DVec3 {
        let mut ws = self.hd.work();
        let s = self.state(x, &mut ws);
        let skin: Vec<DVec3> = (0..self.own).map(|i| ws.p(i)).collect();
        let turn = Turn { pen: self, s, skin };
        let open = [f64::INFINITY; 3];
        let shut = [f64::NEG_INFINITY; 3];
        let runs: Vec<(f64, Vec<f64>)> = (0..starts)
            .into_par_iter()
            .map_init(
                || self.hd.work(),
                |ws, k| {
                    let mut rng = Rng::new(200 + k as u64);
                    let q: [f64; 4] = std::array::from_fn(|_| rng.standard_normal());
                    let x0 = to_rotvec(q);
                    let l = Limits {
                        lo: &shut,
                        hi: &open,
                        scale: Scale::Fixed(&[1.0; 3]),
                        max_nfev: 2000,
                        ftol: 1e-8,
                        xtol: 1e-8,
                    };
                    let r = trf::<4>(&turn, &x0.to_array(), ws, l);
                    (r.cost, r.x)
                },
            )
            .collect();
        let v = DVec3::from_slice(&best(runs).1);
        // the same rotation with an angle up to half a turn: inside the bounds of the solve that follows
        let (sn, cs) = (0.5 * v.length()).sin_cos();
        let a = v.normalize_or_zero() * sn;
        to_rotvec([a.x, a.y, a.z, cs])
    }

    fn report(&self, x: &[f64; N], s: &State<f64>, ws: &mut Work) -> Map<String, Value> {
        let mut contacts = Map::new();
        for k in 0..3 {
            let gap = self.pad_gap(k, s, ws);
            let idx = &self.pads[k];
            // where it touches: along the barrel and round it, the places mean over 0.8 mm of gap
            let (p, u) = (s.p, s.u);
            let place = soft_place(&ws.set[..idx.len()], 0.0008, |j| {
                let i = idx[j] as usize;
                let t = ws.more[i];
                let q = ws.p(i) - p.v() - u.v() * t.clamp(0.0, self.length);
                let q = q / q.length().max(1e-9);
                (ws.set[j], V3::new(q.dot(s.top.v()), q.dot(s.side.v()), t))
            });
            contacts.insert(
                SLOT_NAMES[k].into(),
                json!({"gap_mm": mm(gap, 2), "from_nib_mm": mm(place.z, 1),
                       "clock_deg": py_round(place.y.atan2(place.x).to_degrees(), 0)}),
            );
        }
        let gap = self.web_gap(s, ws);
        let near = (0..self.web.len()).fold(0, |a, b| if ws.set[b] < ws.set[a] { b } else { a });
        let [t, at, up] = self.web_cross(s);
        let web = json!({"gap_mm": mm(gap, 2), "from_nib_mm": mm(ws.more[self.web[near] as usize], 1),
            "crossing": {"from_nib_mm": mm(t, 1), "thumb_to_index": py_round(at, 2), "dorsal": py_round(up, 2)}});
        let inside: Vec<f64> = (0..self.hd.v.len())
            .filter(|&i| ws.more[i] > -0.002 && ws.more[i] < self.length)
            .map(|i| ws.gap[i])
            .collect();
        let low = least(&inside);
        let mut m = Map::new();
        m.insert("contacts".into(), contacts.into());
        m.insert("web".into(), web);
        m.insert("penetration_mm".into(), json!(mm((-low).max(0.0), 3)));
        m.insert("clearance_mm".into(), json!(0.8));
        m.insert("margin_depth_mm".into(), json!(mm((0.0008 - low).max(0.0), 3)));
        m.insert("margin_hits".into(), json!(inside.iter().filter(|g| **g < 0.0008).count()));
        m.insert("finger_clash_mm".into(), json!(mm(self.clash.deepest(&s.posed, ws), 2)));
        let angles: Map<String, Value> =
            NAMES.iter().zip(x).map(|(k, v)| (k.to_string(), json!(py_round(*v, 1)))).collect();
        m.insert("angles_deg".into(), angles.into());
        if let Some(post) = &self.posture {
            let g = rotvec(&V3::new(x[20], x[21], x[22]));
            let w = post.writing(self, &g, &s.p, &s.u, ws, |i| self.hd.vert(&s.posed, i));
            let hits = ws.set[..self.own].iter().filter(|z| **z < -0.0002).count();
            m.insert("writing".into(), post.report(&w, hits));
        }
        m
    }
}

/// The unknowns given, of all of them: the rest stay 0.
struct At<'a, 'b>(&'a Pen<'b>, Stage);

impl Problem for At<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let full = std::array::from_fn(|i| x.get(i).copied().unwrap_or(S::c(0.0)));
        self.0.terms(&full, self.1, ws, out);
    }
}

/// The writing hand's rotation alone, the grip held.
struct Turn<'a, 'b> {
    pen: &'a Pen<'b>,
    s: State<f64>,
    skin: Vec<DVec3>,
}

impl Problem for Turn<'_, '_> {
    fn residuals<S: Num>(&self, x: &[S], ws: &mut Work, out: &mut impl Sink<S>) {
        let post = self.pen.posture.as_ref().expect("a posture to turn to");
        for (i, q) in self.skin.iter().enumerate() {
            (ws.x[i], ws.y[i], ws.z[i]) = (q.x, q.y, q.z);
        }
        let g = rotvec(&V3::new(x[0], x[1], x[2]));
        let (p, u) = (V3::c(self.s.p.v()), V3::c(self.s.u.v()));
        let w = post.writing(self.pen, &g, &p, &u, ws, |i| V3::c(self.skin[i]));
        for (v, (m, s)) in w.shape.iter().zip(&post.target) {
            out.push((*v - *m) * (1.0 / s));
        }
        out.push((w.clear - 0.0008) * (1.0 / 0.0005));
        for f in w.floor {
            out.push(f * (1.0 / 0.004));
        }
    }
}

/// The rotation vector of a quaternion [x, y, z, w] of any length, its angle at most half a turn.
fn to_rotvec(q: [f64; 4]) -> DVec3 {
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt() * if q[3] < 0.0 { -1.0 } else { 1.0 };
    let (v, w) = (DVec3::new(q[0], q[1], q[2]) / n, q[3] / n);
    let angle = 2.0 * v.length().atan2(w);
    let k = if angle <= 1e-3 {
        2.0 + angle * angle / 12.0 + 7.0 * angle.powi(4) / 2880.0
    } else {
        angle / (0.5 * angle).sin()
    };
    v * k
}

// ---------------------------------------------------------------- the writing posture
// pen 45-60 deg above the paper, pointing at or a little outside the shoulder (the lateral tripod crosses the hand
// obliquely, so rolling the hand outward swings the barrel outward), the back of the hand rolled about 35 deg outward,
// the wrist a little extended and ulnar-deviated. Azimuth and tilt count outward as positive.
const TARGETS: [(&str, f64, f64); 5] = [
    ("elevation", 52.0, 7.0),
    ("azimuth", 12.0, 15.0),
    ("tilt", 35.0, 6.0),
    ("extension", 15.0, 12.0),
    ("ulnar", 10.0, 10.0),
];

/// The writing arm and desk the pen's orientation is solved against. World coordinates (the hand model's frame), `up`
/// the vertical (default +Z), `facing` the character's horizontal heading (default -Y, so "outward" is -X for a right
/// hand). Keys:
///   nib          [x, y, z] where the nib writes; a list of points (a nib schedule) is averaged. Required.
///   paper_z      height of the paper above the origin along `up` (default: the nib's height)
///   shoulder     the arm's shoulder joint (a list of points is averaged; default: the model's arm bone head)
///   pole         the elbow pole target (default: outward, back and down of the shoulder)
///   upper, fore  arm segment lengths (default: the model's)
///   table        {"z": top height, "center": [x, y], "radius": R}: the forearm stays `forearm_lift` above the top
///                wherever it is over the table (all of it when center / radius are omitted)
///   forearm_lift (0.028), wrist_lift (0.032: wrist joint above the paper), reach (0.97 of the arm's length)
///   target       {"elevation" | "azimuth" | "tilt" | "extension" | "ulnar": (value deg, tolerance deg)}
struct Posture {
    up: DVec3,
    outward: DVec3,
    sign: f64,
    paper_z: f64,
    nib: DVec3,
    shoulder: DVec3,
    pole: DVec3,
    l_up: f64,
    l_fore: f64,
    /// (the top's height, its centre and radius when it ends somewhere).
    table: Option<(f64, Option<(DVec3, f64)>)>,
    forearm_lift: f64,
    wrist_lift: f64,
    reach_max: f64,
    target: [(f64, f64); 5],
}

struct Writing<S> {
    clear: S,
    /// elevation, azimuth, tilt, extension, ulnar (deg).
    shape: [S; 5],
    reach: S,
    wrist: V3<S>,
    floor: [S; 10],
}

impl Posture {
    fn new(hd: &Hand, p: &Value) -> Result<Posture> {
        let p = p.as_object().ok_or_else(|| anyhow!("a writing posture is a table with at least `nib`"))?;
        let dir = |k: &str, d: DVec3| p.get(k).map_or(Ok(d), vec3);
        let point = |k: &str| p.field(k).map(mean_point).transpose();
        let num = |k: &str, d: f64| p.field(k).map_or(Ok(d), number);
        let up = unit(dir("up", DVec3::Z)?);
        let facing = unit(perp(dir("facing", -DVec3::Y)?, up));
        let outward = facing.cross(up) * hd.chir;
        let nib = point("nib")?.ok_or_else(|| anyhow!("a writing posture needs the nib position (posture['nib'])"))?;
        let paper_z = num("paper_z", nib.dot(up))?;
        let ac = hd.arm_chain;
        let shoulder = point("shoulder")?.unwrap_or(ac[0]);
        ensure!(
            !shoulder.is_nan(),
            "a writing posture needs the shoulder (posture['shoulder']): the model has no arm bone"
        );
        let l_up = num("upper", (ac[0] - ac[1]).length())?;
        let l_fore = num("fore", (ac[1] - ac[2]).length())?;
        ensure!(l_up > 0.0 && l_fore > 0.0, "a writing posture needs the arm lengths (posture['upper'], ['fore'])");
        let table = match p.field("table").and_then(|t| t.as_object()) {
            None => None,
            Some(t) => {
                let z = number(t.get("z").ok_or_else(|| Refusal("KeyError", "'z'".into()))?)?;
                let round = match (t.field("center"), t.field("radius")) {
                    (Some(c), Some(r)) => {
                        let mut c = floats(c)?;
                        c.resize(3, 0.0);
                        Some((DVec3::from_slice(&c), number(r)?))
                    }
                    _ => None,
                };
                Some((z, round))
            }
        };
        let mut target = TARGETS.map(|t| (t.1, t.2));
        if let Some(m) = p.field("target").and_then(|t| t.as_object()) {
            for (k, v) in m {
                let i = TARGETS.iter().position(|t| t.0 == k).ok_or_else(|| {
                    anyhow!("unknown posture target '{k}' (have {})", TARGETS.map(|t| t.0).join(", "))
                })?;
                let a = floats(v)?;
                ensure!(a.len() >= 2, "posture target '{k}' is (degrees, tolerance)");
                target[i] = (a[0], a[1]);
            }
        }
        Ok(Posture {
            up,
            outward,
            sign: hd.chir,
            paper_z,
            nib: nib + (paper_z - nib.dot(up)) * up,
            shoulder,
            pole: point("pole")?.unwrap_or(shoulder + 0.46 * outward - 0.21 * facing - 0.13 * up),
            l_up,
            l_fore,
            table,
            forearm_lift: num("forearm_lift", 0.028)?,
            wrist_lift: num("wrist_lift", 0.032)?,
            reach_max: num("reach", 0.97)?,
            target,
        })
    }

    fn lift(&self) -> f64 {
        self.nib.dot(self.up) - self.paper_z
    }

    fn elbow<S: Num>(&self, w: &V3<S>) -> (V3<S>, S) {
        let d = w.plus(-self.shoulder);
        let len = d.norm();
        let e = d.scale(len.recip());
        let most = 0.999 * (self.l_up + self.l_fore);
        let lc = if len.v() < most { len } else { S::c(most) };
        let a = (lc.sq() + (self.l_up * self.l_up - self.l_fore * self.l_fore)) * (lc * 2.0).recip();
        let hh = (-a.sq() + self.l_up * self.l_up).at_least(0.0).sqrt();
        let side = V3::c(self.pole - self.shoulder).perp(&e).unit();
        ((e.scale(a) + side.scale(hh)).plus(self.shoulder), len)
    }

    /// The writing hand's measures with hand and pen turned by `g` about the nib, the nib at the paper. The heights of
    /// the hand's own skin over the paper are left in `ws.set`; `at(i)` is vertex `i`, posed.
    fn writing<S: Num>(
        &self,
        pen: &Pen,
        g: &M3<S>,
        p: &V3<S>,
        u: &V3<S>,
        ws: &mut Work,
        at: impl Fn(usize) -> V3<S>,
    ) -> Writing<S> {
        let (hd, up) = (pen.hd, self.up);
        let n = g.tmulc(up);
        let (nv, pv, own) = (n.v(), p.v(), pen.own);
        {
            let (x, y, z, h) = (&ws.x[..own], &ws.y[..own], &ws.z[..own], &mut ws.set[..own]);
            let k = self.lift() - pv.dot(nv);
            for i in 0..own {
                h[i] = x[i] * nv.x + y[i] * nv.y + z[i] * nv.z + k;
            }
        }
        let clear = soft_least(&ws.set[..own], 0.0004, |i| (at(i) - *p).dot(&n) + self.lift());
        let u = g.mulv(u);
        let to = unit(perp(self.shoulder - self.nib, up));
        let flat = u.perpc(up);
        let azimuth = flat.dotc(up.cross(to)).atan2(flat.dotc(to)) * self.sign.to_degrees();
        let back = g.mulc(hd.dorsal);
        let tilt = back.dotc(self.outward).atan2(back.dotc(up)) * 1f64.to_degrees();
        let wrist = g.mulv(&(V3::c(hd.h[0]) - *p)).plus(self.nib);
        let (e, reach) = self.elbow(&wrist);
        let fore = (wrist - e).unit();
        let along = g.mulc(hd.along);
        let d = back.perp(&fore).unit();
        let a = g.mulc(hd.across);
        let a = (a.perp(&fore) - d.scale(a.dot(&d))).unit();
        let ahead = along.dot(&fore);
        let extension = along.dot(&d).atan2(ahead) * 1f64.to_degrees();
        let ulnar = along.dot(&a).atan2(ahead) * 1f64.to_degrees();
        let mut floor = [S::c(0.0); 10];
        if let Some((top, round)) = &self.table {
            for (i, f) in floor[..9].iter_mut().enumerate() {
                let mut q = e.times(1.0 - i as f64 / 8.0);
                q.add_scaled(&wrist, i as f64 / 8.0);
                if round.is_none_or(|(c, r)| perp(q.v() - c, up).length() < r) {
                    *f = (-q.dotc(up) + *top + self.forearm_lift).hinge();
                }
            }
        }
        floor[9] = (-wrist.dotc(up) + self.paper_z + self.wrist_lift).hinge();
        Writing { clear, shape: [u.dotc(up).asin_deg(), azimuth, tilt, extension, ulnar], reach, wrist, floor }
    }

    /// Everything but the skin under the paper.
    fn terms<S: Num>(&self, w: &Writing<S>, out: &mut impl Sink<S>) {
        out.push((w.clear - 0.0008) * (1.0 / 0.0005));
        out.push((w.reach - self.reach_max * (self.l_up + self.l_fore)).hinge() * (1.0 / 0.005));
        for f in w.floor {
            out.push(f * (1.0 / 0.004));
        }
        for (v, (m, s)) in w.shape.iter().zip(&self.target) {
            out.push((*v - *m) * (1.0 / s));
        }
    }

    fn report(&self, w: &Writing<f64>, hits: usize) -> Value {
        let mut m = Map::new();
        m.insert("hand_clearance_mm".into(), json!(mm(w.clear, 2)));
        m.insert("paper_hits".into(), json!(hits));
        for (t, v) in TARGETS.iter().zip(w.shape) {
            m.insert(format!("{}_deg", t.0), json!(py_round(v, 1)));
        }
        m.insert("reach_pct".into(), json!(py_round(100.0 * w.reach / (self.l_up + self.l_fore), 1)));
        m.insert("wrist_above_paper_mm".into(), json!(mm(w.wrist.dotc(self.up) - self.paper_z, 1)));
        m.insert("forearm_floor_miss_mm".into(), json!(mm(w.floor.iter().fold(0.0, |a: f64, b| a.max(*b)), 1)));
        m.into()
    }
}

/// The nib's position in the prop's frame: [x, y, z], a number (z along the pen) or nothing (the origin).
fn nib_offset(v: Option<&Value>) -> Result<DVec3> {
    match v {
        None => Ok(DVec3::ZERO),
        Some(v) if v.is_number() => Ok(DVec3::new(0.0, 0.0, number(v)?)),
        Some(v) => vec3(v),
    }
}

/// The pen grip.
///
/// prop     {"length": m (nib to cap), "radius": m, or a list of (distance from the nib, radius) pairs, "tip": length of
///          the conical tip when radius is a number (default 3 radius), "nib_offset": the nib in the prop's own frame}.
///          The prop's frame, which the answer places: +Z from the nib toward the cap, +X the side of the barrel facing
///          the back of the hand (the clip side), Y = Z x X.
/// posture  none: the grip in the hand only. Else the writing arm and desk ([`Posture`]).
/// slots    {"index" | "thumb" | "middle": (clock deg, from m, to m)} contact slots on the barrel
/// curls    {"index" | "middle": (mcp, pip, dip), "thumb": (mcp, ip)} joint bends wanted (deg)
/// seeds    starts of the grip solve (default 12); orient_starts: of the writing rotation's (32)
/// nfev     evaluation limits: reach, grip, fingers with pen, everything
pub fn solve(hd: &Hand, prop: &Map<String, Value>, params: &Map<String, Value>) -> Result<Answer> {
    keywords(params, "solve_pen", &["posture", "slots", "curls", "seeds", "workers", "orient_starts", "nfev"])?;
    let pen = Pen::new(hd, prop, params)?;
    let seeds = params.field("seeds").map_or(Ok(12), count)?;
    let starts = params.field("orient_starts").map_or(Ok(32), count)?;
    ensure!(seeds >= 1 && starts >= 1, "a pen grip needs at least one seed");
    let nfev = limits(params.field("nfev"), [800, 800, 1500, 1500])?;
    let offset = nib_offset(prop.field("nib_offset"))?;
    let runs: Vec<_> = (0..seeds as u64).into_par_iter().map(|s| pen.grip_seed(s, &nfev)).collect();
    let (cost, z) = best(runs);
    let mut x: [f64; N] = std::array::from_fn(|i| z.get(i).copied().unwrap_or(0.0));
    let (stage, n) = if pen.posture.is_some() {
        let turn = pen.orientation(&x, starts as usize);
        x[20..].copy_from_slice(&turn.to_array());
        (Stage::All, N)
    } else {
        (Stage::Grip, 20)
    };
    let l = Limits {
        lo: &pen.lo[..n],
        hi: &pen.hi[..n],
        scale: Scale::Fixed(&pen.scale[..n]),
        max_nfev: nfev[3],
        ftol: 1e-8,
        xtol: 1e-12,
    };
    let at = At(&pen, stage);
    let r = if stage == Stage::All { trf::<24>(&at, &x, &mut hd.work(), l) } else { Solved { x: z, cost } };
    let near = if stage == Stage::All { 0.01 } else { 0.0005 };
    let r = shaken::<24>(&at, r, hd, &pen.scale[..n], near, l);
    x[..n].copy_from_slice(&r.x);
    let cost = r.cost;
    let mut ws = hd.work();
    let s = pen.state(&x, &mut ws);
    let (top, u) = (s.top.v(), s.u.v());
    let r = DMat3::from_cols(top, u.cross(top), u);
    let quat = pen.posture.is_some().then(|| {
        let g = rotvec(&V3::<f64>::new(x[20], x[21], x[22])).v();
        mat_to_quat(&(g * r))
    });
    let report = pen.report(&x, &s, &mut ws);
    let mut a = Answer::new(hd.rotations(&pen.degrees(&x)), r, s.p.v() - r * offset, report, cost, seeds, Some(&x));
    a.quat = quat;
    Ok(a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_barrel_is_a_cylinder_with_a_cone_or_the_profile_given() {
        let cone = Barrel::new(&json!(0.004), None).unwrap();
        for (t, r) in [(0.0, 0.0006), (0.006, 0.002), (0.012, 0.004), (0.1, 0.004)] {
            assert!((cone.r(t) - r).abs() < 1e-15);
        }
        let p = Barrel::new(&json!([[0.02, 0.005], [0.0, 0.001], [0.1, 0.004]]), None).unwrap();
        for (t, r) in [(-1.0, 0.001), (0.01, 0.003), (0.06, 0.0045), (1.0, 0.004)] {
            assert!((p.r(t) - r).abs() < 1e-15);
        }
    }

    #[test]
    fn a_rotation_vector_of_a_quaternion_turns_the_short_way() {
        let v = to_rotvec([0.0, 0.0, -2.0 * 0.6, -2.0 * 0.8]);
        assert!((v.z - 2.0 * 0.6f64.atan2(0.8)).abs() < 1e-14 && v.x == 0.0);
    }
}
