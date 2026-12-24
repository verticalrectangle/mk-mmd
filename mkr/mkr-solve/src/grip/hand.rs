//! One hand at rest: the wrist and five finger chains, the skin near them and its weights, the anatomy the grips work in
//! (along, across, ventral; the fingers' flexion and spread axes; the skin of every phalanx), and the hand posed.
//!
//! A pose is 21 joint angles ([`DOF`] order). The hand is posed straight into the grip's own frame: a bone's rotation
//! and head there ([`Posed`]), then its skin. The skin lies sorted by the bones that move it, coordinate by coordinate,
//! so skinning it is a few straight loops; a single vertex comes with its derivatives from [`Hand::vert`].

use anyhow::{Result, bail, ensure};
use glam::{DMat3, DVec3};
use mk_base::np;

use super::ad::{M3, Num, V3};

pub const FINGERS: [&str; 5] = ["thumb", "index", "middle", "ring", "little"];
pub const FOUR: [&str; 4] = ["index", "middle", "ring", "little"];
pub const DOF: [&str; 21] = [
    "index_mcp", "index_pip", "index_dip", "index_spr", "middle_mcp", "middle_pip", "middle_dip", "middle_spr",
    "ring_mcp", "ring_pip", "ring_dip", "ring_spr", "little_mcp", "little_pip", "little_dip", "little_spr", "t_palmar",
    "t_radial", "t_roll", "t_mcp", "t_ip",
];
/// The wrist and four chain entries a finger.
pub const BONES: usize = 21;
pub const THUMB: usize = 0;
pub const INDEX: usize = 1;
pub const MIDDLE: usize = 2;
pub const RING: usize = 3;
pub const LITTLE: usize = 4;

/// The chain index of joint `j` (0 to 3, 3 the tip) of a finger (THUMB to LITTLE).
#[inline(always)]
pub const fn bone(finger: usize, j: usize) -> usize {
    1 + 4 * finger + j
}

pub fn unit(v: DVec3) -> DVec3 {
    v / v.length()
}

pub fn perp(v: DVec3, axis: DVec3) -> DVec3 {
    v - v.dot(axis) * axis
}

/// The rotation by `deg` about `axis`.
pub fn turned(axis: DVec3, deg: f64) -> DMat3 {
    super::ad::about(unit(axis), deg.to_radians()).v()
}

/// The hand as the build measured it, before its anatomy is known.
#[derive(Clone)]
pub struct Skin {
    pub side: char,
    pub names: Vec<String>,
    pub parents: Vec<i64>,
    pub heads: Vec<DVec3>,
    pub tails: Vec<DVec3>,
    pub rest_rot: Vec<DMat3>,
    pub v: Vec<DVec3>,
    /// (vertices, BONES + 1): the last column is the skin that stays put.
    pub w: Vec<f64>,
    /// The heads of the upper arm, forearm and hand (NaN where the model has none).
    pub arm_chain: [DVec3; 3],
}

impl Skin {
    /// The first vertex in each `spacing`-metre cell of the wrist's own frame: enough skin for contacts, wherever the
    /// hand sits.
    pub fn thinned(&self, spacing: f64) -> Skin {
        let to = self.rest_rot[0].transpose();
        let mut seen = std::collections::HashSet::new();
        let keep: Vec<usize> = (0..self.v.len())
            .filter(|&i| seen.insert((to * (self.v[i] - self.heads[0]) / spacing).floor().to_array().map(|c| c as i64)))
            .collect();
        let k = BONES + 1;
        Skin {
            v: keep.iter().map(|&i| self.v[i]).collect(),
            w: keep.iter().flat_map(|&i| self.w[i * k..(i + 1) * k].iter().copied()).collect(),
            ..self.clone()
        }
    }
}

/// The vertices `from..to` of one influence: they follow the same bone.
struct Run {
    from: usize,
    to: usize,
    bone: usize,
}

/// One influence of every vertex: its weight, and its rest place from the bone's head times that weight.
#[derive(Default)]
struct Pull {
    runs: Vec<Run>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    w: Vec<f64>,
    bone: Vec<u32>,
}

pub struct Hand {
    pub side: char,
    /// 1 for a right hand, -1 for a left.
    pub chir: f64,
    pub names: Vec<String>,
    pub h: [DVec3; BONES],
    pub tails: [DVec3; BONES],
    pub rest_rot: [DMat3; BONES],
    parents: [usize; BONES],
    pub arm_chain: [DVec3; 3],
    /// The skin at rest, sorted by its bones.
    pub v: Vec<DVec3>,
    /// The bone that moves each vertex most (BONES: none of the hand's).
    pub dom: Vec<usize>,
    pulls: Vec<Pull>,

    pub along: DVec3,
    pub across: DVec3,
    pub ventral: DVec3,
    pub dorsal: DVec3,
    pub radial: DVec3,
    pub palm_c: DVec3,
    pub palm_length: f64,
    pub bone_dir: [DVec3; BONES],
    /// Each bone's skin radius.
    pub radius: [f64; BONES],
    pub pad_t: DVec3,
    axes: [DVec3; 21],
}

/// A hand posed in a grip's frame: every bone's rotation from rest, and its head.
#[derive(Clone, Copy)]
pub struct Posed<S> {
    pub m: [M3<S>; BONES],
    pub t: [V3<S>; BONES],
}

/// What one start of a solve computes in, allocated once.
#[derive(Default)]
pub struct Work {
    /// The posed skin.
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    /// A distance per vertex, or a few.
    pub gap: Vec<f64>,
    pub more: Vec<f64>,
    /// The values of one contact set.
    pub set: Vec<f64>,
}

impl Work {
    #[inline(always)]
    pub fn p(&self, i: usize) -> DVec3 {
        DVec3::new(self.x[i], self.y[i], self.z[i])
    }
}

impl Hand {
    pub fn new(s: &Skin) -> Result<Hand> {
        ensure!(s.side == 'L' || s.side == 'R', "side must be L or R, got '{}'", s.side);
        let n = s.v.len();
        ensure!(
            s.heads.len() == BONES
                && s.tails.len() == BONES
                && s.rest_rot.len() == BONES
                && s.parents.len() == BONES
                && s.names.len() == BONES
                && s.w.len() == n * (BONES + 1),
            "hand model needs {BONES} chain entries and weights (n, {})",
            BONES + 1
        );
        let mut parents = [0; BONES];
        for (i, p) in s.parents.iter().enumerate().skip(1) {
            ensure!(*p >= 0 && (*p as usize) < i, "hand model: chain entry {i} comes before its parent {p}");
            parents[i] = *p as usize;
        }
        // every vertex's influences, the strongest first; what stays put moves with the wrist, which never turns
        let row = |i: usize| &s.w[i * (BONES + 1)..(i + 1) * (BONES + 1)];
        let mut skin: Vec<(usize, Vec<(usize, f64)>, usize)> = (0..n)
            .map(|i| {
                let dom = (0..=BONES).fold(0, |a, b| if row(i)[b] > row(i)[a] { b } else { a });
                let mut by: Vec<(usize, f64)> = (0..BONES).map(|b| (b, row(i)[b])).collect();
                by[0].1 += row(i)[BONES];
                by.retain(|b| b.1 > 0.0);
                by.sort_by(|a, b| b.1.total_cmp(&a.1));
                (dom, by, i)
            })
            .collect();
        skin.sort_by(|a, b| {
            let key = |s: &(usize, Vec<(usize, f64)>, usize)| (s.0, s.1.first().map(|b| b.0), s.1.get(1).map(|b| b.0));
            (key(a), a.2).cmp(&(key(b), b.2))
        });
        let slots = skin.iter().map(|v| v.1.len()).max().unwrap_or(0);
        let mut pulls = Vec::new();
        for k in 0..slots {
            let mut p = Pull::default();
            for (at, (_, by, i)) in skin.iter().enumerate() {
                let (b, w) = by.get(k).copied().unwrap_or((usize::MAX, 0.0));
                let q = if w > 0.0 { (s.v[*i] - s.heads[b]) * w } else { DVec3::ZERO };
                p.x.push(q.x);
                p.y.push(q.y);
                p.z.push(q.z);
                p.w.push(w);
                p.bone.push(b.min(BONES) as u32);
                if w > 0.0 {
                    match p.runs.last_mut() {
                        Some(r) if r.bone == b && r.to == at => r.to = at + 1,
                        _ => p.runs.push(Run { from: at, to: at + 1, bone: b }),
                    }
                }
            }
            pulls.push(p);
        }
        let v: Vec<DVec3> = skin.iter().map(|x| s.v[x.2]).collect();
        let dom: Vec<usize> = skin.iter().map(|x| x.0).collect();

        let chir = if s.side == 'R' { 1.0 } else { -1.0 };
        let h: [DVec3; BONES] = s.heads[..].try_into().unwrap();
        let tails: [DVec3; BONES] = s.tails[..].try_into().unwrap();
        let end = |i: usize| if i + 1 < BONES && s.parents[i + 1] == i as i64 { h[i + 1] } else { tails[i] };
        let first = |f: usize| h[bone(f, 0)];
        let along = unit(first(MIDDLE) - h[0]);
        let across = unit(first(LITTLE) - first(INDEX));
        let ventral = unit(along.cross(across)) * chir;
        let radial = -across;
        let palm_c = (first(INDEX) + first(MIDDLE) + first(RING) + first(LITTLE) + h[0]) / 5.0;
        let bone_dir: [DVec3; BONES] = std::array::from_fn(|i| unit(end(i) - h[i]));
        let radius = std::array::from_fn(|i| {
            let ab = end(i) - h[i];
            let off: Vec<f64> = (0..n)
                .filter(|&k| dom[k] == i)
                .map(|k| (v[k] - (h[i] + ab * ((v[k] - h[i]).dot(ab) / ab.dot(ab)).clamp(0.0, 1.0))).length())
                .collect();
            if off.len() < 4 { 0.006 } else { np::median(&off) }
        });
        let t = |j: usize| h[bone(THUMB, j)];
        let t_dir = unit(t(3) - t(1));
        // the gloved thumb has no nail: its pad is the side its rest pose bends toward at the last joint (between the
        // little finger's side and the palm's, as anatomy says), or that by anatomy when the rest thumb is straight
        let mut bend = perp(unit(t(3) - t(2)) - unit(t(2) - t(1)), t_dir);
        if bend.length() < 0.02 {
            bend = perp(across + ventral, t_dir);
        }
        let pad_t = unit(bend);
        let mut axes = [DVec3::ZERO; 21];
        for f in 0..4 {
            let d = bone_dir[bone(f + 1, 0)];
            let flex = unit(d.cross(ventral)); // + curls the finger toward the palm
            axes[4 * f..4 * f + 3].fill(flex);
            axes[4 * f + 3] = unit(d.cross(radial)); // + swings it toward the thumb
        }
        let flex = unit(t_dir.cross(pad_t));
        axes[16] = unit(t_dir.cross(ventral)); // out of the palm's plane
        axes[17] = unit(t_dir.cross(radial)); // away from the index, in the plane
        axes[18] = chir * t_dir;
        axes[19] = flex;
        axes[20] = flex;
        Ok(Hand {
            side: s.side,
            chir,
            names: s.names.clone(),
            h,
            tails,
            rest_rot: s.rest_rot[..].try_into().unwrap(),
            parents,
            arm_chain: s.arm_chain,
            v,
            dom,
            pulls,
            along,
            across,
            ventral,
            dorsal: -ventral,
            radial,
            palm_c,
            palm_length: (first(MIDDLE) - h[0]).length(),
            bone_dir,
            radius,
            pad_t,
            axes,
        })
    }

    pub fn work(&self) -> Work {
        let z = || vec![0.0; self.v.len()];
        Work { x: z(), y: z(), z: z(), gap: z(), more: z(), set: z() }
    }

    // ---- kinematics
    /// The hand posed by its joint angles (deg), in the frame of axes `r` (columns) at `p`; in its own without one.
    pub fn pose<S: Num>(&self, deg: &[S; 21], frame: Option<(&M3<S>, &V3<S>)>) -> Posed<S> {
        let zero = V3::c(DVec3::ZERO);
        let (m0, t0) = match frame {
            None => (M3::c(&DMat3::IDENTITY), V3::c(self.h[0])),
            Some((r, p)) => (r.transpose(), r.tmulv(&(V3::c(self.h[0]) - *p))),
        };
        let mut o = Posed { m: [m0; BONES], t: [zero; BONES] };
        o.t[0] = t0;
        let turn = |m: &M3<S>, k: usize| about_axis(m, self.axes[k], deg[k]);
        for i in 1..BONES {
            let up = self.parents[i];
            let m = o.m[up];
            o.t[i] = o.t[up] + m.mulc(self.h[i] - self.h[up]);
            let (f, j) = ((i - 1) / 4, (i - 1) % 4);
            o.m[i] = match (f, j) {
                (_, 3) => m,
                (THUMB, 0) => turn(&turn(&turn(&m, 16), 17), 18),
                (THUMB, j) => turn(&m, 18 + j),
                (f, 0) => turn(&turn(&m, 4 * (f - 1)), 4 * (f - 1) + 3),
                (f, j) => turn(&m, 4 * (f - 1) + j),
            };
        }
        o
    }

    /// The hand posed by its joints' rotations ([`Hand::rotations`]) in a frame.
    pub fn pose_by(&self, q: &[DMat3; BONES], (r, p): (&M3<f64>, &V3<f64>)) -> Posed<f64> {
        let mut o = self.pose(&[0.0; 21], Some((r, p)));
        for i in 1..BONES {
            let up = self.parents[i];
            o.t[i] = o.t[up] + o.m[up].mulc(self.h[i] - self.h[up]);
            o.m[i] = o.m[up].mulm(&q[i]);
        }
        o
    }

    /// Every vertex of the posed skin (linear blend), into `ws`.
    pub fn skin<S: Num>(&self, p: &Posed<S>, ws: &mut Work) {
        let n = self.v.len();
        for (r, out) in [&mut ws.x, &mut ws.y, &mut ws.z].into_iter().enumerate() {
            let out = &mut out[..n];
            for (k, q) in self.pulls.iter().enumerate() {
                if k == 0 {
                    out.fill(0.0);
                }
                for run in &q.runs {
                    let (m, t) = (p.m[run.bone].v(), p.t[run.bone].v());
                    let (a, b, c, t) = (m.x_axis[r], m.y_axis[r], m.z_axis[r], t[r]);
                    let s = run.from..run.to;
                    let (x, y, z, w) = (&q.x[s.clone()], &q.y[s.clone()], &q.z[s.clone()], &q.w[s.clone()]);
                    for ((((o, x), y), z), w) in out[s].iter_mut().zip(x).zip(y).zip(z).zip(w) {
                        *o += a * x + b * y + c * z + t * w;
                    }
                }
            }
        }
    }

    /// One vertex of the posed skin, with its derivatives.
    #[inline]
    pub fn vert<S: Num>(&self, p: &Posed<S>, i: usize) -> V3<S> {
        let mut o = V3::c(DVec3::ZERO);
        for q in &self.pulls {
            let w = q.w[i];
            if w > 0.0 {
                let b = q.bone[i] as usize;
                let m = &p.m[b];
                o.add_scaled(&m.x, q.x[i]);
                o.add_scaled(&m.y, q.y[i]);
                o.add_scaled(&m.z, q.z[i]);
                o.add_scaled(&p.t[b], w);
            }
        }
        o
    }

    // ---- surfaces
    /// The vertices moved most by one of `bones`.
    pub fn of(&self, bones: &[usize]) -> Vec<u32> {
        (0..self.v.len()).filter(|&i| bones.contains(&self.dom[i])).map(|i| i as u32).collect()
    }

    /// The skin that follows the hand's own bones.
    pub fn own(&self) -> Vec<u32> {
        self.pick(|i| self.dom[i] < BONES)
    }

    pub fn pick(&self, f: impl Fn(usize) -> bool) -> Vec<u32> {
        (0..self.v.len()).filter(|&i| f(i)).map(|i| i as u32).collect()
    }

    /// The skin of phalanx `b` facing `side` (a rest direction: the cosine over 0.3), between the shares lo..hi of its
    /// extent along the bone.
    pub fn surface(&self, b: usize, side: DVec3, lo: f64, hi: f64) -> Result<Vec<u32>> {
        let idx = self.of(&[b]);
        if idx.is_empty() {
            let name = if self.names[b].is_empty() { b.to_string() } else { self.names[b].clone() };
            bail!("no skin is weighted mostly to {name}");
        }
        let a = self.bone_dir[b];
        let s: Vec<f64> = idx.iter().map(|&i| (self.v[i as usize] - self.h[b]).dot(a)).collect();
        let (low, high) = s.iter().fold((f64::MAX, f64::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        Ok(idx
            .iter()
            .zip(&s)
            .filter(|(i, s)| {
                let off = self.v[**i as usize] - self.h[b] - a * **s;
                let f = (**s - low) / (high - low).max(1e-12);
                off.dot(side) > 0.3 * off.length() && f >= lo - 1e-9 && f <= hi + 1e-9
            })
            .map(|(i, _)| *i)
            .collect())
    }

    // ---- results in the model's terms
    /// Every joint's rotation from rest, in rest axes, relative to its parent's.
    pub fn rotations(&self, deg: &[f64; 21]) -> [DMat3; BONES] {
        let r = |k: usize| super::ad::about(self.axes[k], deg[k].to_radians()).v();
        std::array::from_fn(|i| match i {
            0 => DMat3::IDENTITY,
            i => match ((i - 1) / 4, (i - 1) % 4) {
                (_, 3) => DMat3::IDENTITY,
                (THUMB, 0) => r(16) * r(17) * r(18),
                (THUMB, j) => r(18 + j),
                (f, 0) => r(4 * (f - 1)) * r(4 * (f - 1) + 3),
                (f, j) => r(4 * (f - 1) + j),
            },
        })
    }

    /// (bone, [w, x, y, z]): every finger joint's rotation in its own rest axes, w >= 0. The wrist and the tips are not
    /// driven.
    pub fn local_quats(&self, q: &[DMat3; BONES]) -> Vec<(String, [f64; 4])> {
        (0..5)
            .flat_map(|f| (0..3).map(move |j| bone(f, j)))
            .filter(|&i| !self.names[i].is_empty())
            .map(|i| {
                let r = self.rest_rot[i];
                let q = mat_to_quat(&(r.transpose() * q[i] * r));
                (self.names[i].clone(), if q[0] < 0.0 { q.map(|c| -c) } else { q })
            })
            .collect()
    }

    /// The frame of axes `r` at `p` in the wrist bone's rest frame at the wrist's head: 4x4, row by row.
    pub fn frame_in_wrist(&self, r: &DMat3, p: DVec3) -> [[f64; 4]; 4] {
        let to = self.rest_rot[0].transpose();
        let (m, t) = (to * *r, to * (p - self.h[0]));
        [
            [m.x_axis.x, m.y_axis.x, m.z_axis.x, t.x],
            [m.x_axis.y, m.y_axis.y, m.z_axis.y, t.y],
            [m.x_axis.z, m.y_axis.z, m.z_axis.z, t.z],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }
}

/// m times the rotation by `deg` about `axis`.
#[inline]
fn about_axis<S: Num>(m: &M3<S>, axis: DVec3, deg: S) -> M3<S> {
    let rad = deg.v().to_radians();
    let q = super::ad::about(axis, rad).v();
    let mut o = m.mulm(&q);
    if S::DIFF {
        // d(m q) / d angle = m [axis]x q
        let k = DMat3::from_cols(
            axis.cross(q.x_axis),
            axis.cross(q.y_axis),
            axis.cross(q.z_axis),
        );
        let d = m.v() * k * 1f64.to_radians();
        for (c, d) in [(&mut o.x, d.x_axis), (&mut o.y, d.y_axis), (&mut o.z, d.z_axis)] {
            c.x.lean(&deg, d.x);
            c.y.lean(&deg, d.y);
            c.z.lean(&deg, d.z);
        }
    }
    o
}

/// The unit quaternion [w, x, y, z] of a rotation (from its largest diagonal term).
pub fn mat_to_quat(m: &DMat3) -> [f64; 4] {
    super::shared::quat_of(&M3::<f64>::c(m))
}

/// The rotation of a unit quaternion [w, x, y, z].
pub fn quat_to_mat(q: [f64; 4]) -> DMat3 {
    let [w, x, y, z] = q;
    DMat3::from_cols(
        DVec3::new(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        DVec3::new(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        DVec3::new(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)),
    )
}
