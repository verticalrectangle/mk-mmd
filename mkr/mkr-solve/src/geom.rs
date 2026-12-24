//! The solvers' shared geometry (geom): rotations, the collision shapes that ride on bones and
//! objects, how deep a point lies in them, the chains of a rig and which shapes each of their bones collides with.
//!
//! Grade A where it feeds a choice (the collision enables), 64-bit floats throughout.

use std::collections::{BTreeSet, HashMap};

use anyhow::{Result, bail, ensure};
use serde::Deserialize;

pub type V3 = [f64; 3];
/// A 3x3 matrix, row by row.
pub type M3 = [f64; 9];

/// Points tried along a chain segment (the share of the way from its head to its end).
pub const SAMPLES: [f64; 3] = [1.0 / 3.0, 2.0 / 3.0, 1.0];
/// Metres near a chain's root without collisions with the body it hangs from.
pub const ANCHOR_FREE: f64 = 0.25;

pub const EYE: M3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

#[inline(always)]
pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline(always)]
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline(always)]
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline(always)]
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
#[inline(always)]
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
/// `a` made unit (a zero vector stays near zero, as numpy's `v / maximum(|v|, 1e-12)`).
#[inline(always)]
pub fn unit(a: V3) -> V3 {
    let n = norm(a).max(1e-12);
    [a[0] / n, a[1] / n, a[2] / n]
}
#[inline(always)]
pub fn mul_v(m: &M3, v: V3) -> V3 {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}
/// The transpose of `m` times `v`.
#[inline(always)]
pub fn tmul_v(m: &M3, v: V3) -> V3 {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}
#[inline(always)]
pub fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| {
        let (r, c) = (i / 3 * 3, i % 3);
        a[r] * b[c] + a[r + 1] * b[c + 3] + a[r + 2] * b[c + 6]
    })
}
#[inline(always)]
pub fn transpose(m: &M3) -> M3 {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

/// Unit quaternion w x y z -> matrix.
#[inline(always)]
pub fn quat_to_mat(q: [f64; 4]) -> M3 {
    let [w, x, y, z] = q;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// Rotation matrix -> unit quaternion w x y z, its largest part positive (Shepperd: worked out from that part).
#[inline]
pub fn mat_to_quat(r: &M3) -> [f64; 4] {
    let t = [r[0] + r[4] + r[8], r[0], r[4], r[8]];
    let mut k = 0;
    for i in 1..4 {
        if t[i] > t[k] {
            k = i;
        }
    }
    let s = |v: f64| 2.0 * v.max(1e-12).sqrt();
    let q = match k {
        0 => {
            let s = s(1.0 + t[0]);
            [0.25 * s, (r[7] - r[5]) / s, (r[2] - r[6]) / s, (r[3] - r[1]) / s]
        }
        1 => {
            let s = s(1.0 + r[0] - r[4] - r[8]);
            [(r[7] - r[5]) / s, 0.25 * s, (r[1] + r[3]) / s, (r[2] + r[6]) / s]
        }
        2 => {
            let s = s(1.0 - r[0] + r[4] - r[8]);
            [(r[2] - r[6]) / s, (r[1] + r[3]) / s, 0.25 * s, (r[5] + r[7]) / s]
        }
        _ => {
            let s = s(1.0 - r[0] - r[4] + r[8]);
            [(r[3] - r[1]) / s, (r[2] + r[6]) / s, (r[5] + r[7]) / s, 0.25 * s]
        }
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    q.map(|v| v / n)
}

/// The product of two quaternions w x y z.
#[inline(always)]
pub fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}
#[inline(always)]
pub fn conj(q: [f64; 4]) -> [f64; 4] {
    [q[0], -q[1], -q[2], -q[3]]
}

// ---------------------------------------------------------------- the rig's description, as far as a solver reads it
/// What rig.json says of a model's chains and bodies.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Rig {
    #[serde(default)]
    pub bodies: Vec<Body>,
    #[serde(default)]
    pub chains: Vec<Chain>,
    #[serde(default)]
    pub bones: HashMap<String, RestBone>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct RestBone {
    pub head: V3,
}

/// A collision body of the model, riding on `bone` (`geom` in the bone's rest frame).
#[derive(Clone, Debug, Default, Deserialize)]
pub struct Body {
    #[serde(default)]
    pub bone: Option<String>,
    #[serde(default)]
    pub geom: Option<Geom>,
    #[serde(default)]
    pub group: Option<i64>,
    #[serde(default)]
    pub no_collide: Vec<i64>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
#[allow(non_snake_case)]
pub enum Geom {
    Sphere { c: V3, R: f64 },
    Capsule { a: V3, b: V3, R: f64 },
    Box { M: [[f64; 4]; 4], half: V3 },
}

/// A chain of the rig: its bones root first, `parents` their places in it (-1 the root).
#[derive(Clone, Debug, Deserialize)]
pub struct Chain {
    pub family: String,
    #[serde(default)]
    pub root: Option<String>,
    pub anchor: String,
    pub bones: Vec<String>,
    pub parents: Vec<i64>,
    pub ends: Vec<V3>,
    pub body_radius: Vec<f64>,
    #[serde(default)]
    pub ties: Vec<String>,
}

/// A thing that moves shapes or chains: (kind, owner, name).
pub type Source = (String, String, String);

/// [kind, owner, name] with what is left out empty.
pub fn source(v: Vec<String>) -> Source {
    let mut v = v.into_iter();
    let mut next = || v.next().unwrap_or_default();
    (next(), next(), next())
}

fn one_source<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Source, D::Error> {
    Ok(source(Vec::deserialize(d)?))
}

/// A collider of the scene, resolved to its source's frame.
#[derive(Clone, Debug, Deserialize)]
pub struct Item {
    #[serde(default, deserialize_with = "one_source")]
    pub source: Source,
    #[serde(default)]
    pub tag: String,
    #[serde(default)]
    pub model: Option<usize>,
    #[serde(default)]
    pub families: Option<Vec<String>>,
    #[serde(flatten)]
    pub solid: Solid,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
#[allow(non_snake_case)]
pub enum Solid {
    Sphere { c: V3, R: f64 },
    Capsule { a: V3, b: V3, R: f64 },
    Box { M: [[f64; 4]; 4], half: V3, rnd: f64 },
    Cylinder { M: [[f64; 4]; 4], R: f64, hh: f64, rnd: f64 },
    Floor { z: f64 },
}

// ---------------------------------------------------------------- shapes
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Sphere,
    Capsule,
    Box,
    Cylinder,
}

/// A shape: in its source's frame, or (`Shape::world`) in the world.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub kind: Kind,
    /// Its source's index.
    pub src: usize,
    /// A sphere's or box's or cylinder's centre, a capsule's one end.
    pub c: V3,
    /// A capsule's other end.
    pub b: V3,
    /// A box's or cylinder's axes (columns).
    pub m: M3,
    /// Radius (sphere, capsule, cylinder).
    pub r: f64,
    /// A box's half extents; a cylinder's half height is `half[2]`.
    pub half: V3,
    /// How far the edges are rounded.
    pub rnd: f64,
}

/// What a shape is called and what it collides with.
#[derive(Clone, Debug)]
pub struct Label {
    pub tag: String,
    /// The rig body it is.
    pub model: Option<usize>,
    /// The chain families it collides with (None: all).
    pub families: Option<Vec<String>>,
}

/// The shapes of a solve, each riding on a source; `finish` puts them in the order of their kinds.
#[derive(Clone, Debug, Default)]
pub struct Shapes {
    pub sources: Vec<Source>,
    index: HashMap<Source, usize>,
    pub items: Vec<Shape>,
    pub labels: Vec<Label>,
    pub floor: Option<f64>,
}

fn placed(m: &[[f64; 4]; 4]) -> (V3, M3) {
    ([m[0][3], m[1][3], m[2][3]], std::array::from_fn(|i| m[i / 3][i % 3]))
}

impl Shapes {
    pub fn src(&mut self, s: &Source) -> usize {
        if let Some(&i) = self.index.get(s) {
            return i;
        }
        self.sources.push(s.clone());
        self.index.insert(s.clone(), self.sources.len() - 1);
        self.sources.len() - 1
    }

    pub fn add(&mut self, solid: &Solid, source: &Source, label: Label) {
        let (kind, c, b, m, r, half, rnd) = match *solid {
            Solid::Floor { z } => {
                self.floor = Some(z);
                return;
            }
            Solid::Sphere { c, R } => (Kind::Sphere, c, c, EYE, R, [0.0; 3], 0.0),
            Solid::Capsule { a, b, R } => (Kind::Capsule, a, b, EYE, R, [0.0; 3], 0.0),
            Solid::Box { ref M, half, rnd } => {
                let (c, m) = placed(M);
                (Kind::Box, c, c, m, 0.0, half, rnd)
            }
            Solid::Cylinder { ref M, R, hh, rnd } => {
                let (c, m) = placed(M);
                (Kind::Cylinder, c, c, m, R, [0.0, 0.0, hh], rnd)
            }
        };
        let src = self.src(source);
        self.items.push(Shape { kind, src, c, b, m, r, half, rnd });
        self.labels.push(label);
    }

    pub fn add_item(&mut self, it: &Item) {
        self.add(&it.solid, &it.source, Label { tag: it.tag.clone(), model: it.model, families: it.families.clone() });
    }

    /// The model's own collision bodies, riding on its bones, but those of `skip` bones.
    pub fn add_model(&mut self, bodies: &[Body], armature: &str, skip: &BTreeSet<&str>) {
        for (k, body) in bodies.iter().enumerate() {
            let (Some(bone), Some(g)) = (body.bone.as_deref().filter(|b| !b.is_empty()), &body.geom) else { continue };
            if skip.contains(bone) {
                continue;
            }
            let solid = match *g {
                Geom::Sphere { c, R } => Solid::Sphere { c, R },
                Geom::Capsule { a, b, R } => Solid::Capsule { a, b, R },
                Geom::Box { M, half } => Solid::Box { M, half, rnd: 0.6 * half[0].min(half[1]).min(half[2]) },
            };
            let source = ("bone".into(), armature.into(), bone.into());
            self.add(&solid, &source, Label { tag: "body".into(), model: Some(k), families: None });
        }
    }

    /// Spheres first, then capsules, boxes and cylinders, each kind in the order it was added.
    pub fn finish(&mut self) {
        let mut order: Vec<usize> = (0..self.items.len()).collect();
        order.sort_by_key(|&i| self.items[i].kind);
        self.items = order.iter().map(|&i| self.items[i]).collect();
        self.labels = order.iter().map(|&i| self.labels[i].clone()).collect();
    }

    /// Every source the solve needs must have been among the `n` given.
    pub fn check_sources(&self, n: usize) -> Result<()> {
        ensure!(self.sources.len() == n, "spec.sources lacks {:?}", &self.sources[n..]);
        Ok(())
    }
}

impl Shape {
    /// The shape in the world, its source turned by `rot` and standing at `p`.
    pub fn world(&self, rot: &M3, p: V3) -> Shape {
        let mut s = *self;
        s.c = add(p, mul_v(rot, self.c));
        match self.kind {
            Kind::Sphere => s.b = s.c,
            Kind::Capsule => s.b = add(p, mul_v(rot, self.b)),
            _ => s.m = mul(rot, &self.m),
        }
        s
    }

    /// How deep a point `x` of radius `r` lies in this shape (> 0: inside) and the way out of it.
    pub fn depth(&self, x: V3, r: f64) -> (f64, V3) {
        match self.kind {
            Kind::Sphere | Kind::Capsule => {
                let mut c = self.c;
                if self.kind == Kind::Capsule {
                    let ab = sub(self.b, self.c);
                    let t = (dot(sub(x, self.c), ab) / dot(ab, ab).max(1e-12)).clamp(0.0, 1.0);
                    c = add(c, scale(ab, t));
                }
                let d = sub(x, c);
                let dist = norm(d);
                let den = dist.max(1e-9);
                (self.r + r - dist, [d[0] / den, d[1] / den, d[2] / den])
            }
            Kind::Box => {
                let l = tmul_v(&self.m, sub(x, self.c));
                let h: V3 = std::array::from_fn(|i| (self.half[i] - self.rnd).max(1e-6));
                let e: V3 = std::array::from_fn(|i| l[i] - l[i].clamp(-h[i], h[i]));
                let dist = norm(e);
                let clear = r + self.rnd;
                if dist > 1e-9 {
                    return (clear - dist, mul_v(&self.m, [e[0] / dist, e[1] / dist, e[2] / dist]));
                }
                let mut ax = 0; // inside: leave by the nearest face
                for i in 1..3 {
                    if h[i] - l[i].abs() < h[ax] - l[ax].abs() {
                        ax = i;
                    }
                }
                let mut n = [0.0; 3];
                n[ax] = if l[ax] < 0.0 { -1.0 } else { 1.0 };
                (h[ax] - l[ax].abs() + clear, mul_v(&self.m, n))
            }
            Kind::Cylinder => {
                let l = tmul_v(&self.m, sub(x, self.c));
                let (rc, hh) = ((self.r - self.rnd).max(1e-6), (self.half[2] - self.rnd).max(1e-6));
                let rad = (l[0] * l[0] + l[1] * l[1]).sqrt();
                let den = rad.max(1e-9);
                let (rx, ry) = (l[0] / den, l[1] / den);
                let q = rad.min(rc);
                let e = [l[0] - rx * q, l[1] - ry * q, l[2] - l[2].clamp(-hh, hh)];
                let dist = norm(e);
                let clear = r + self.rnd;
                if dist > 1e-9 {
                    return (clear - dist, mul_v(&self.m, [e[0] / dist, e[1] / dist, e[2] / dist]));
                }
                let (side, top) = (rc - rad, hh - l[2].abs());
                let n = if side < top { [rx, ry, 0.0] } else { [0.0, 0.0, if l[2] >= 0.0 { 1.0 } else { -1.0 }] };
                (side.min(top) + clear, mul_v(&self.m, n))
            }
        }
    }

    /// The radius of a ball about the shape's middle that holds it.
    pub fn bound(&self) -> f64 {
        match self.kind {
            Kind::Sphere => self.r,
            Kind::Capsule => self.r + 0.5 * norm(sub(self.b, self.c)),
            Kind::Box => norm(self.half),
            Kind::Cylinder => (self.r * self.r + self.half[2] * self.half[2]).sqrt(),
        }
    }
}

// ---------------------------------------------------------------- chains
/// The bones of a rig's chains of chosen families, each chain root first.
#[derive(Clone, Debug, Default)]
pub struct Chains {
    pub bones: Vec<String>,
    pub parent: Vec<i64>,
    pub anchor: Vec<String>,
    pub family: Vec<String>,
    /// Where each bone's segment starts and ends at rest (the solve sets them in world space).
    pub head: Vec<V3>,
    pub end: Vec<V3>,
    pub radius: Vec<f64>,
    /// The metres of chain from its root to each segment's end, in the rig's own space.
    pub arc: Vec<f64>,
    group: Vec<Option<i64>>,
    mask: Vec<Vec<i64>>,
}

impl Chains {
    pub fn new(rig: &Rig, families: Option<&[String]>) -> Result<Chains> {
        let bodies: HashMap<&str, &Body> =
            rig.bodies.iter().filter_map(|b| Some((b.bone.as_deref().filter(|n| !n.is_empty())?, b))).collect();
        let mut c = Chains::default();
        for ch in &rig.chains {
            if families.is_some_and(|f| !f.contains(&ch.family)) {
                continue;
            }
            let base = c.bones.len();
            let n = ch.bones.len();
            ensure!(
                ch.parents.len() == n && ch.ends.len() == n && ch.body_radius.len() == n,
                "chain {:?}: its parents, ends and body_radius do not match its {n} bones",
                ch.root
            );
            for i in 0..n {
                let name = &ch.bones[i];
                let Some(rest) = rig.bones.get(name) else { bail!("the rig has no bone {name:?}") };
                let p = if ch.parents[i] >= 0 { base as i64 + ch.parents[i] } else { -1 };
                ensure!(p < c.bones.len() as i64, "strands: chain bones must come after their parents (geom.Chains order)");
                c.arc.push(norm(sub(ch.ends[i], rest.head)) + if p < 0 { 0.0 } else { c.arc[p as usize] });
                c.bones.push(name.clone());
                c.parent.push(p);
                c.anchor.push(ch.anchor.clone());
                c.family.push(ch.family.clone());
                c.head.push(rest.head);
                c.end.push(ch.ends[i]);
                c.radius.push(ch.body_radius[i]);
                let b = bodies.get(name.as_str());
                c.group.push(Some(b.and_then(|b| b.group).unwrap_or(-1)));
                c.mask.push(b.map(|b| b.no_collide.clone()).unwrap_or_default());
            }
        }
        Ok(c)
    }

    pub fn len(&self) -> usize {
        self.bones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
    }
}

/// Whether any of the samples of the segment `head` .. `end` (radius `r`) lies inside `s`.
pub fn overlaps(s: &Shape, head: V3, end: V3, r: f64) -> bool {
    SAMPLES.iter().any(|&f| s.depth(add(head, scale(sub(end, head), f)), r).0 > 0.0)
}

/// Which shapes each chain bone collides with, (bones x shapes), `rest` the shapes in the rest pose. Skipped: a body of
/// the model the bone already overlaps at rest (the author meant it: hair roots in the head); within `anchor_free` (one
/// a bone) of the root, the body the chain hangs from and every pair the PMX masks exclude; the masks everywhere with
/// `use_masks`. A shape of the scene collides always, or with the families it names.
pub fn enables(ch: &Chains, sh: &Shapes, rest: &[Shape], bodies: &[Body], radius: &[f64], use_masks: bool, anchor_free: &[f64]) -> Vec<bool> {
    let k = rest.len();
    let mut out = vec![true; ch.len() * k];
    for (i, row) in out.chunks_exact_mut(k.max(1)).enumerate() {
        let near = ch.arc[i] < anchor_free[i];
        for (j, on) in row.iter_mut().enumerate() {
            let label = &sh.labels[j];
            *on = match label.model {
                None => label.families.as_ref().is_none_or(|f| f.contains(&ch.family[i])),
                Some(m) => {
                    let body = &bodies[m];
                    let masked = body.group.is_some_and(|g| ch.mask[i].contains(&g))
                        || ch.group[i].is_some_and(|g| body.no_collide.contains(&g));
                    !(near && body.bone.as_deref() == Some(&ch.anchor[i]) || (near || use_masks) && masked)
                        && !overlaps(&rest[j], ch.head[i], ch.end[i], radius[i])
                }
            };
        }
    }
    out
}
