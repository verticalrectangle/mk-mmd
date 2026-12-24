//! Automatic prop cards (docs/design.md: PMX props): what a card says about an imported prop, from its geometry.
//!
//! Triangles and bodies are in the prop's frame (metres, Z up). The collider shapes come back as geometry; the caller
//! makes them objects and writes them into the card. Choices grade A, places within 1e-9.

use anyhow::{Result, bail};
use glam::{DMat3, DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::Repr;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

const ORIGINS: [&str; 3] = ["floor_center", "center", "keep"];
/// A box collider is never thinner: a cloth or a card has no thickness.
const MIN_THICKNESS: f64 = 0.01;
/// The share of the occupied footprint a level has to cover to be the top face.
const TOP_SHARE: f64 = 0.4;
/// The top face lies within the larger of this and this share of the height of the prop's highest point.
const TOP_NEAR: (f64, f64) = (0.02, 0.12);
/// Cells along the longer side of the footprint.
const GRID: f64 = 96.0;

pub type Tri = [DVec3; 3];

/// The lowest and highest corner of the triangles.
pub fn bounds(tris: &[Tri]) -> Result<(DVec3, DVec3)> {
    if tris.is_empty() {
        bail!("the prop has no triangles");
    }
    let all = tris.iter().flatten();
    Ok(all.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p))))
}

/// The move that puts the origin at the centre of the footprint with the lowest point at 0 (`floor_center`), at the centre
/// of the bounds (`center`) or where the author had it (`keep`).
pub fn origin_shift(lo: DVec3, hi: DVec3, origin: &str) -> Result<DVec3> {
    let c = (lo + hi) / 2.0;
    Ok(match origin {
        "keep" => DVec3::ZERO,
        "center" => -c,
        "floor_center" => DVec3::new(-c.x, -c.y, -lo.z),
        _ => bail!("origin must be one of ('floor_center', 'center', 'keep'), got {}", origin.repr()),
    })
}

/// Hands `put` points on the triangles no further than `spacing` apart: each triangle is cut at its edges' middles until
/// its edges are that short, then its corners and its centroid are taken.
fn sample_points(tris: &[Tri], spacing: f64, put: &mut impl FnMut(DVec3)) {
    let mut todo: Vec<(Tri, u32)> = tris.iter().map(|t| (*t, 0)).collect();
    while let Some(([a, b, c], depth)) = todo.pop() {
        let long = |p: DVec3, q: DVec3| (q - p).length_squared().sqrt() > spacing;
        let whole = !(long(a, b) || long(b, c) || long(c, a));
        if whole || depth == 9 {
            [a, b, c].into_iter().for_each(&mut *put);
            if whole {
                put((a + b + c) / 3.0);
            }
            continue;
        }
        let (ab, bc, ca) = ((a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0);
        todo.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]].map(|t| (t, depth + 1)));
    }
}

/// The top face of a prop that is roughly flat on top.
#[derive(Clone, Debug, PartialEq)]
pub struct Top {
    pub z: f64,
    pub center: [f64; 2],
    pub size: [f64; 2],
    /// of a round top
    pub radius: Option<f64>,
    /// the share of its size's rectangle it covers
    pub fill: f64,
    /// the share of the occupied footprint
    pub share: f64,
}

/// The highest level of the prop's height map that covers enough of its footprint, when it lies near the prop's top.
pub fn top_surface(tris: &[Tri]) -> Result<Option<Top>> {
    let (lo, hi) = bounds(tris)?;
    let span = (hi - lo).truncate().max(DVec2::splat(1e-6));
    let cell = (span.max_element() / GRID).clamp(0.003, 0.05);
    let n = (span / cell).ceil().max(DVec2::ONE);
    let (nx, ny) = (n.x as usize, n.y as usize);
    let mut map = vec![f64::NEG_INFINITY; nx * ny];
    sample_points(tris, cell * 0.7, &mut |p| {
        let at = |v: f64, n: usize| ((v / cell) as usize).min(n - 1);
        let h = &mut map[at(p.x - lo.x, nx) * ny + at(p.y - lo.y, ny)];
        *h = h.max(p.z);
    });
    let height = hi.z - lo.z;
    let tol = 0.006 + 0.01 * height;
    let mut h: Vec<f64> = map.iter().copied().filter(|h| h.is_finite()).collect();
    h.sort_unstable_by(|a, b| b.total_cmp(a));
    let cells = h.len() as f64;
    // the first (highest) level with enough cells no more than `tol` below it
    let enough = |i: &usize| (h.partition_point(|v| *v >= h[*i] - tol) - i) as f64 >= TOP_SHARE * cells;
    let Some(z_top) = (0..h.len()).find(enough).map(|i| h[i]) else { return Ok(None) };
    if hi.z - z_top > TOP_NEAR.0.max(TOP_NEAR.1 * height) + 1e-9 {
        return Ok(None);
    }
    let (mut heights, mut x, mut y) = (Vec::new(), (usize::MAX, 0), (usize::MAX, 0));
    for (i, h) in map.iter().enumerate().filter(|(_, h)| h.is_finite() && **h >= z_top - tol) {
        heights.push(*h);
        let (ix, iy) = (i / ny, i % ny);
        (x, y) = ((x.0.min(ix), x.1.max(ix)), (y.0.min(iy), y.1.max(iy)));
    }
    let count = heights.len() as f64;
    let (x0, x1) = (lo.x + x.0 as f64 * cell, lo.x + (x.1 + 1) as f64 * cell);
    let (y0, y1) = (lo.y + y.0 as f64 * cell, lo.y + (y.1 + 1) as f64 * cell);
    let (w, d) = (x1 - x0, y1 - y0);
    let fill = count * cell * cell / (w * d).max(1e-12);
    let round = (0.7..=0.86).contains(&fill) && (w - d).abs() <= 0.1 * w.max(d);
    Ok(Some(Top {
        z: np::sum(&heights) / count,
        center: [(x0 + x1) / 2.0, (y0 + y1) / 2.0],
        size: [places(w, 4), places(d, 4)],
        radius: round.then(|| places((w + d) / 4.0, 4)),
        fill: places(fill.min(1.0), 3),
        share: places(count / cells, 3),
    }))
}

/// `v` to `n` decimals, as Python rounds.
fn places(v: f64, n: usize) -> f64 {
    format!("{v:.n$}").parse().unwrap_or(v)
}

/// A bone of a prop: its parent, and how many vertices it moves most.
#[derive(Clone, Debug)]
pub struct Bone<'a> {
    pub name: &'a str,
    pub parent: Option<&'a str>,
    pub verts: usize,
}

/// The bones that move part of the prop, the ones with most vertices first: those that carry vertices (8 and a hundredth of
/// all), other than the one base that carries the rest. A prop on one bone has none.
pub fn moving_parts<'a>(bones: &[Bone<'a>]) -> Vec<&'a str> {
    let total: usize = bones.iter().map(|b| b.verts).sum();
    let carries = |b: &&Bone| b.verts >= 8 && b.verts as f64 >= 0.01 * total as f64;
    let mut parts: Vec<&Bone> = bones.iter().filter(carries).collect();
    if parts.len() <= 1 {
        return Vec::new();
    }
    let names: HashSet<&str> = parts.iter().map(|b| b.name).collect();
    let parents: HashMap<&str, Option<&str>> = bones.iter().map(|b| (b.name, b.parent)).collect();
    let above = |b: &str| std::iter::successors(parents.get(b).copied().flatten(), |p| parents.get(p).copied().flatten());
    let tops: Vec<&str> = parts.iter().map(|b| b.name).filter(|b| !above(b).any(|p| names.contains(p))).collect();
    if let [base] = tops[..] {
        parts.retain(|b| b.name != base);
    }
    parts.sort_by(|a, b| b.verts.cmp(&a.verts).then(a.name.cmp(b.name)));
    parts.iter().map(|b| b.name).collect()
}

/// The form of a rigid body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Sphere,
    Capsule,
    Box,
}

/// A rigid body of a prop.
#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub form: Form,
    /// It follows its bone (a stand-in of the prop), rather than being moved by the physics (a cord, an ear).
    pub fixed: bool,
    pub center: DVec3,
    /// its axes in the prop's frame, by columns
    pub rot: DMat3,
    /// half its size along them
    pub half: DVec3,
}

/// A collider as geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Sphere { c: DVec3, r: f64 },
    Capsule { a: DVec3, b: DVec3, r: f64 },
    Box { center: DVec3, rot: DMat3, half: DVec3 },
}

/// The colliders of the bodies that follow their bone.
pub fn shapes_from_bodies(bodies: &[Body]) -> Vec<Shape> {
    let shape = |b: &Body| {
        let half = b.half.max(DVec3::splat(1e-4));
        match b.form {
            Form::Sphere => Shape::Sphere { c: b.center, r: half.max_element() },
            Form::Capsule => {
                // along its longest side
                let ax = (1..3).fold(0, |m, i| if half[i] > half[m] { i } else { m });
                let r = half[(ax + 1) % 3].max(half[(ax + 2) % 3]);
                let e = b.rot.col(ax) * (half[ax] - r).max(0.0);
                Shape::Capsule { a: b.center - e, b: b.center + e, r }
            }
            Form::Box => Shape::Box { center: b.center, rot: b.rot, half },
        }
    };
    bodies.iter().filter(|b| b.fixed).map(shape).collect()
}

/// One box over the bounds.
pub fn box_shape(lo: DVec3, hi: DVec3) -> Shape {
    let half = ((hi - lo) / 2.0).max(DVec3::splat(MIN_THICKNESS / 2.0));
    Shape::Box { center: (lo + hi) / 2.0, rot: DMat3::IDENTITY, half }
}

/// The words of a shape in a log: `capsule R 0.012 length 0.300`.
impl std::fmt::Display for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Shape::Sphere { r, .. } => write!(f, "sphere R {r:.3}"),
            Shape::Capsule { a, b, r } => write!(f, "capsule R {r:.3} length {:.3}", a.distance(*b)),
            Shape::Box { half, .. } => {
                write!(f, "box {:.3} x {:.3} x {:.3}", 2.0 * half.x, 2.0 * half.y, 2.0 * half.z)
            }
        }
    }
}

/// What a card says of the prop beside its geometry.
#[derive(Clone, Copy, Debug)]
pub struct Source<'a> {
    /// `pmx`, `gltf`
    pub kind: &'a str,
    pub name: &'a str,
    pub source: &'a str,
    /// the bones that move part of it ([`moving_parts`]): {bone, parent, head, tail, vertices} each
    pub parts: &'a [Value],
    pub armature: Option<&'a str>,
    /// the side it is seen from (`-Y`)
    pub front: &'a str,
    /// where its origin was put ([`origin_shift`])
    pub origin: &'a str,
}

/// The automatic card of an imported prop, its triangles already moved to its origin: size and bounds, a point to look at,
/// the plane things rest on when it is flat on top, and the colliders of its bodies (else a box). The card's `colliders` is
/// empty until the caller has made objects of the shapes.
pub fn make_card(of: &Source, tris: &[Tri], bodies: &[Body]) -> Result<(Value, Vec<Shape>)> {
    debug_assert!(ORIGINS.contains(&of.origin));
    let round = |v: DVec3| v.to_array().map(|x| places(x, 4));
    let (lo, hi) = bounds(tris)?;
    let mut usage = json!({"look": [{"name": "center", "point": round((lo + hi) / 2.0)}]});
    let mut stats = json!({"triangles": tris.len()});
    if let Some(top) = top_surface(tris)? {
        let center = [top.center[0], top.center[1], places(top.z, 4)];
        let mut plane = json!({"name": "top", "type": "plane", "center": center, "normal": [0, 0, 1]});
        match top.radius {
            Some(r) => plane["radius"] = r.into(),
            None => plane["size"] = json!(top.size),
        }
        usage["rest"] = json!([plane]);
        stats["top"] = json!({"fill": top.fill, "share": top.share});
    }
    let mut shapes = shapes_from_bodies(bodies);
    stats["rigid_bodies"] = json!({"static": shapes.len(), "skipped": bodies.len() - shapes.len()});
    stats["colliders_from"] = if shapes.is_empty() { "bounds" } else { "rigid bodies" }.into();
    if shapes.is_empty() {
        shapes.push(box_shape(lo, hi));
    }
    let card = json!({
        "schema": 1, "name": of.name, "kind": of.kind, "source": of.source, "size": round(hi - lo), "origin": of.origin,
        "front": of.front, "bounds": {"min": round(lo), "max": round(hi)}, "slots": {}, "use": usage, "colliders": [],
        "parts": of.parts, "armature": of.armature, "stats": stats,
    });
    Ok((card, shapes))
}
