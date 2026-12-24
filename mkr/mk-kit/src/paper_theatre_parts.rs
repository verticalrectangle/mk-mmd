//! Meshes of paper plates and of the paper theatre's own objects (the Python's `library/sets/paper_theatre_parts.py`; the
//! drawing and the layout are [`crate::paper_theatre`]).
//!
//! Every paper plate is cut with the cut-out kit's scissors ([`crate::scissor`]: straight snips that turn a few degrees,
//! their joints a hair off the drawn line) and made a closed plate with rolled edges ([`crate::slab`]; a plate with holes,
//! the moon with its rabbit, by [`holed_slab`]); the backdrop is cut flat and bent onto its plan; the curtains are
//! accordion-folded sheets (their folds deepen where they are gathered) with gilt tie-backs; the floor's cut front edge
//! shows the corrugation's liners and flutes over its dark inside; pencil lines are strips on the paper.
//!
//! A face's material is its role's place in [`paper_theatre::mats`]. Topology is grade A, positions grade B.

use crate::paper_theatre::{
    self as pt, Corrugated, Curtain, Cut, FLUTE, PAPER, Part, Pencil, Plate, THREAD_R, bounds, bow_y, crc32, mat,
};
use crate::scissor::{self, Snips, scissor};
use crate::slab::{self, Rows, SlabOpts, facing, outward, rim_quads, slab};
use glam::{DVec2, DVec3};
use mk_base::np::{arange, linspace, linspace_open};
use mk_base::rng::Rng;
use mk_geo::shell::{Rings, SweepOpts, TubeOpts, mitre_offsets, skin, sweep};
use mk_geo::{Mesh, merge};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

/// A pencil line's width.
pub const PENCIL_W: f64 = 0.005;
/// The largest rolled edge (card); paper rolls 0.35 of its thickness.
pub const R_EDGE: f64 = 0.005;
/// A pencil line's thickness, and how far it stands off the paper.
pub const PENCIL_T: f64 = 0.0004;

/// The outline as scissors cut it (None: as drawn, counter-clockwise). The points inside a snip sag a hair into the paper
/// (a hole's: away from the hole), so the face's fill keeps every edge.
pub fn cut(p: &[DVec2], seed: u64, spec: Option<Cut>, hole: bool) -> Vec<DVec2> {
    let Some(c) = spec else { return slab::ccw(p) };
    let sag = (0.04 * c.step).min(0.00025);
    let least = (0.25 * c.snip).min(0.004);
    scissor(p, seed, c.step, Snips { snip: c.snip, least, wobble: c.wobble, sag: if hole { -sag } else { sag }, ..Default::default() })
}

/// [`slab()`] with holes: the outer outline and every hole get the same rolled rim (a hole's rings run clockwise, so its rim
/// faces into the hole), the faces are one fill of the plate between them. All of one material.
pub fn holed_slab(
    outline: &[DVec2], holes: &[Vec<DVec2>], top: impl Fn(f64, f64) -> f64, bottom: impl Fn(f64, f64) -> f64, r: f64,
    spacing: f64, mat: u16,
) -> Mesh {
    const N: usize = 2;
    const ROWS: usize = 2 * (N + 1);
    let round = slab::fillet_profile(r, N);
    let (mut v, mut q) = (Vec::new(), Vec::new());
    let mut flat: Vec<DVec2> = Vec::new(); // every loop's inner ring, then the lattice
    let (mut front, mut back): (Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new()); // the vertex at each of them
    let mut inner: Vec<std::ops::Range<usize>> = Vec::with_capacity(1 + holes.len());
    for k in 0..=holes.len() {
        let mut w = slab::ccw(if k == 0 { outline } else { &holes[k - 1] });
        if k > 0 {
            w.reverse();
        }
        let mitre = mitre_offsets(&w);
        let (m, off) = (w.len(), v.len() as u32);
        for row in 0..ROWS {
            let (d, h) = round[row.min(ROWS - 1 - row)];
            v.extend(w.iter().zip(&mitre).map(|(&p, &q)| {
                let p = p + d * q;
                let y = if row <= N { top(p.x, p.y) + h } else { bottom(p.x, p.y) - h };
                DVec3::new(p.x, y, p.y)
            }));
        }
        rim_quads(off, ROWS, m, &mut q);
        let start = flat.len();
        flat.extend(w.iter().zip(&mitre).map(|(&p, &q)| p + r * q));
        inner.push(start..start + m);
        front.extend(off..off + m as u32);
        back.extend((0..m as u32).map(|j| off + ((ROWS - 1) * m) as u32 + j));
    }
    // a hole's box spares nearly every point the walk round its edge
    let margin = 0.7 * spacing;
    let boxes: Vec<(DVec2, DVec2)> = inner[1..].iter().map(|h| bounds(&flat[h.clone()])).collect();
    let near = |p: DVec2, by: f64| {
        boxes.iter().enumerate().filter(move |(_, (lo, hi))| {
            p.x > lo.x - by && p.x < hi.x + by && p.y > lo.y - by && p.y < hi.y + by
        })
    };
    let rings = flat.clone();
    let loops: Vec<Rows> = inner.iter().map(|r| Rows::new(&rings[r.clone()])).collect();
    let mut grid = slab::lattice(&rings[inner[0].clone()], spacing, margin);
    grid.retain(|&p| near(p, margin).all(|(k, _)| !loops[k + 1].inside(p) && loops[k + 1].clear(p, margin)));
    let ni = grid.len() as u32;
    flat.extend_from_slice(&grid);
    let mut t = slab::delaunay(&flat, 1e-12);
    t.retain(|t| {
        let c = slab::centre(&flat, t);
        loops[0].inside(c) && !near(c, 0.0).any(|(k, _)| loops[k + 1].inside(c))
    });
    let base = v.len() as u32;
    front.extend(base..base + ni);
    back.extend(base + ni..base + 2 * ni);
    v.extend(grid.iter().map(|p| DVec3::new(p.x, top(p.x, p.y), p.y)));
    v.extend(grid.iter().map(|p| DVec3::new(p.x, bottom(p.x, p.y), p.y)));
    let mut faces = Vec::with_capacity(2 * t.len());
    faces.extend(t.iter().map(|f| facing(&v, f.map(|k| front[k as usize]), -1.0)));
    faces.extend(t.iter().map(|f| facing(&v, f.map(|k| back[k as usize]), 1.0)));
    outward(Mesh::new(v, q, faces, mat))
}

/// A plate as a closed mesh in its object's frame: cut, filled, rolled, bowed, placed.
pub fn plate_mesh(p: &Plate, seed: u64) -> Mesh {
    plate_mesh_in(p, seed, mat)
}

/// [`plate_mesh`] of a prop with roles of its own: `mat` gives a role's material index.
pub fn plate_mesh_in(p: &Plate, seed: u64, mat: impl Fn(&str) -> u16) -> Mesh {
    let ring = cut(&p.outline, seed, p.cut, false);
    let holes: Vec<Vec<DVec2>> = p.holes.iter().enumerate().map(|(k, h)| cut(h, seed + 1 + k as u64, p.cut, true)).collect();
    let r = (0.35 * p.thick).min(R_EDGE);
    let step = p.cut.map_or(0.004, |c| c.step);
    let least = |q: &[DVec2]| {
        let (lo, hi) = bounds(q);
        (hi - lo).min_element()
    };
    let mut spacing = (0.22 * least(&ring)).max((1.6 * step).max(0.004)).min(0.12);
    if !holes.is_empty() {
        // a lattice finer than the holes' features keeps their edges
        let finest = holes.iter().map(|h| least(h)).fold(f64::INFINITY, f64::min);
        spacing = (0.08 * finest).max(0.004).min(spacing);
    }
    let spacing = p.spacing.unwrap_or(spacing); // a big sheet with small holes: their rings keep them
    let front = |x: f64, _: f64| p.y + bow_y(p.bow, x);
    let back = |x: f64, _: f64| p.y + p.thick + bow_y(p.bow, x);
    let role = mat(p.role);
    let m = if holes.is_empty() {
        let edge = p.edge.map(&mat);
        let o = SlabOpts { r, n: 2, wall: 1, spacing, mat: role, mat_wall: edge.as_slice(), mat_back: edge };
        slab(&ring, front, back, o)
    } else {
        holed_slab(&ring, &holes, front, back, r, spacing, role)
    };
    match p.frame {
        Some((r, t)) => m.apply(r, t),
        None => m,
    }
}

/// A round rod from `a` to `b` (10 sides are usual).
pub fn tube(a: DVec3, b: DVec3, r: f64, role: &str, sides: usize) -> Mesh {
    mk_geo::shell::tube(&[a, b], r, TubeOpts { sides, mat: mat(role), ..Default::default() })
}

/// A thread a metre long from the origin straight down (its object is scaled along z to the thread's length).
pub fn thread() -> Mesh {
    tube(DVec3::ZERO, DVec3::NEG_Z, THREAD_R, "thread", 6)
}

/// A closed thin band along `path` lying on a surface whose normal is `normal(i)` at its point i: `width` across, `thick`
/// off the surface, `lift` clear of it (a pencil line, a strip of card glued on its edge). Closed all round, so it never
/// leaves an open edge to a renderer's shadow volumes. `ring`: the path is one.
pub fn band_on(
    path: &[DVec3], normal: impl Fn(usize) -> DVec3, width: f64, thick: f64, role: &str, lift: f64, ring: bool,
) -> Mesh {
    let n = path.len();
    let mut p = Vec::with_capacity(4 * (n + 1) + 2);
    for i in 0..n {
        let up = normal(i).normalize();
        let along = if ring {
            path[(i + 1) % n] - path[(i + n - 1) % n]
        } else if i == 0 {
            path[1] - path[0]
        } else if i + 1 == n {
            path[n - 1] - path[n - 2]
        } else {
            (path[i + 1] - path[i - 1]) / 2.0
        };
        let across = up.cross(along);
        let half = 0.5 * width * (across / across.length().max(1e-12));
        let (c, up) = (path[i] + up * lift, thick * up);
        p.extend([c - half, c + half, c + half + up, c - half + up]);
    }
    if ring {
        p.extend_from_within(..4);
    }
    let m = skin(Rings { p, m: 4 }, [!ring; 2], true, mat(role), false);
    outward(if ring { m.weld(1e-7) } else { m })
}

/// [`band_on`] a flat surface, along an open path.
pub fn band(path: &[DVec3], normal: DVec3, width: f64, thick: f64, role: &str, lift: f64) -> Mesh {
    band_on(path, |_| normal, width, thick, role, lift, false)
}

/// The straight line from `a` to `b` in pieces no shorter than `step`.
pub fn line(a: DVec2, b: DVec2, step: f64) -> Vec<DVec2> {
    let n = (((b - a).length() / step) as usize).max(1) + 1;
    linspace(0.0, 1.0, n).into_iter().map(|u| a + u * (b - a)).collect()
}

/// The paths of pencil marks in the drawing's plane, a hand's wobble on the ruled lines, and whether each is a ring.
pub fn pencil_paths(pen: &Pencil, seed: u64) -> Vec<(Vec<DVec2>, bool)> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(pen.lines.len() + pen.circles.len() + 2 * pen.crosses.len());
    for &(a, b) in &pen.lines {
        let mut p = line(a, b, 0.02);
        let turns = linspace(0.0, rng.uniform(2.0, 4.0) * PI, p.len());
        p.iter_mut().zip(turns).for_each(|(p, a)| p.y += 0.004 * a.sin()); // not quite ruled
        out.push((p, false));
    }
    for &(c, r) in &pen.circles {
        let around = linspace_open(0.0, TAU, (TAU * r / 0.015) as usize);
        out.push((around.into_iter().map(|t| c + r * DVec2::from_angle(t)).collect(), true));
    }
    for &(c, r) in &pen.crosses {
        for d in [DVec2::new(r, 0.0), DVec2::new(0.0, r)] {
            out.push((line(c - d, c + d, 0.01), false));
        }
    }
    out
}

/// The pencil lines on the backdrop, drawn in its unrolled (s, z) and bent onto it.
fn sky_pencil(pen: &Pencil, sky: &pt::Sky, seed: u64) -> impl Iterator<Item = Mesh> {
    pencil_paths(pen, seed).into_iter().map(|(p, ring)| {
        let v: Vec<DVec3> = p.iter().map(|p| sky.bend(DVec3::new(p.x, 0.0, p.y))).collect();
        band_on(&v, |i| sky.plan(p[i].x).1.extend(0.0), PENCIL_W, PENCIL_T, "pencil", PENCIL_T, ring)
    })
}

/// The floor's cut front edge: its dark inside, the two liners and the flutes' wave (kraft strips over it), standing clear
/// of the edge's scissor wobble.
fn corrugated(c: &Corrugated) -> [Mesh; 4] {
    let (h, zm) = (c.z1 - c.z0, 0.5 * (c.z0 + c.z1));
    let ruled = |z: f64, y: f64| -> Vec<DVec3> {
        line(DVec2::new(c.x0, z), DVec2::new(c.x1, z), 0.2).into_iter().map(|p| DVec3::new(p.x, y, p.y)).collect()
    };
    let strip = |path: &[DVec3], width: f64, role: &str| band(path, DVec3::NEG_Y, width, 0.0008, role, 0.0);
    let flutes: Vec<DVec3> = arange(c.x0, c.x1, 0.004)
        .into_iter()
        .map(|x| DVec3::new(x, c.y - 0.0035, zm + 0.5 * (h - 0.016) * (TAU * (x - c.x0) / FLUTE).sin()))
        .collect();
    [
        strip(&ruled(zm, c.y - 0.0025), h, "cardboard_dark"),
        strip(&ruled(c.z1 - 0.0035, c.y - 0.0035), 0.007, "cardboard"),
        strip(&ruled(c.z0 + 0.0035, c.y - 0.0035), 0.007, "cardboard"),
        strip(&flutes, 0.0045, "cardboard"),
    ]
}

/// One object's mesh in its own frame.
pub fn part_mesh(part: &Part, seed: u64) -> Mesh {
    let s = &part.special;
    let mut meshes: Vec<Mesh> = part
        .plates
        .par_iter()
        .enumerate()
        .map(|(k, p)| {
            let m = plate_mesh(p, crc32(&format!("{seed}:{}:{k}", part.name)) as u64);
            match &s.bend {
                Some(sky) if k == 0 || (s.bend_all && p.frame.is_none()) => outward(m.map(|v| sky.bend(v))),
                _ => m,
            }
        })
        .collect();
    meshes.extend(part.tubes.iter().map(|t| tube(t.a, t.b, t.r, t.role, 10)));
    meshes.extend(part.brads.iter().map(|b| scissor::brad(DVec2::new(b.x, b.z), b.head, b.back, mat("brad"))));
    if let Some(c) = &s.corrugated {
        meshes.extend(corrugated(c));
    }
    meshes.extend(s.pencil_floor.iter().map(|&(a, b)| {
        let p: Vec<DVec3> = line(a, b, 0.02).into_iter().map(|p| p.extend(0.0)).collect();
        band(&p, DVec3::Z, PENCIL_W, PENCIL_T, "pencil", PENCIL_T)
    }));
    if let (Some(pen), Some(sky)) = (&s.pencil_sky, &s.bend) {
        meshes.extend(sky_pencil(pen, sky, crc32(&format!("{seed}:sky pencil")) as u64));
    }
    meshes.extend(s.strips.iter().map(|b| band(&b.path, b.normal, b.width, PENCIL_T, b.role, b.lift)));
    meshes.extend(s.cords.iter().map(|c| {
        mk_geo::shell::tube(&c.path, c.r, TubeOpts { sides: 8, mat: mat(c.role), ..Default::default() })
    }));
    merge(meshes.iter().chain(&s.meshes))
}

/// A curtain in its hinge's frame: the accordion-folded sheet (a closed thin solid, its hem cut a little wavy), the gilt
/// band it is gathered with and the tassel; and its flex shape: how far each vertex moves along y at the key's value 1.
pub fn curtain_mesh(c: &Curtain, seed: u64) -> (Mesh, Vec<f64>) {
    let (top, k) = (c.top(), 2 * c.pleats);
    let z = linspace(0.03, top, ((top - 0.03) / 0.035) as usize + 1);
    let u = linspace(0.0, 1.0, 2 * k + 1);
    let mut rng = Rng::new(seed);
    let hem: Vec<f64> =
        u.iter().map(|u| 0.03 + 0.010 * (PI * c.pleats as f64 * u).sin().abs() + rng.uniform(0.0, 0.003)).collect();
    let (nr, nu) = (z.len(), u.len());
    let off = (nr * nu) as u32;
    let mut v = Vec::with_capacity(2 * nr * nu);
    for y in [-0.5 * PAPER, 0.5 * PAPER] {
        for (i, &z) in z.iter().enumerate() {
            v.extend(u.iter().zip(&hem).map(|(&u, &hem)| {
                let z = if i == 0 { hem } else { z };
                let (px, py) = c.pleat(u, z);
                DVec3::new(px - c.hinge.x, py + y, z - c.hinge.z)
            }));
        }
    }
    let id = |i: usize, j: usize| (i * nu + j) as u32;
    let mut q = Vec::with_capacity(2 * (nr - 1) * (nu - 1) + 2 * (nr + nu));
    for i in 0..nr - 1 {
        q.extend((0..nu - 1).map(|j| [id(i, j), id(i, j + 1), id(i + 1, j + 1), id(i + 1, j)]));
    }
    for f in 0..q.len() {
        let [a, b, c, d]: [u32; 4] = q[f];
        q.push([d + off, c + off, b + off, a + off]);
    }
    let rim: Vec<u32> = (0..nu)
        .map(|j| id(0, j))
        .chain((1..nr).map(|i| id(i, nu - 1)))
        .chain((0..nu - 1).rev().map(|j| id(nr - 1, j)))
        .chain((1..nr - 1).rev().map(|i| id(i, 0)))
        .collect();
    q.extend(rim.iter().zip(rim[1..].iter().chain(&rim[..1])).map(|(&a, &b)| [b, a, a + off, b + off]));
    let sheet = outward(Mesh::quads(v, q, mat("curtain")));
    let mut flex: Vec<f64> = sheet.v.iter().map(|p| -c.billow(p.z + c.hinge.z)).collect();

    // the gilt band round the gathered paper at the tie, and its tassel on the inner side
    let xi = c.pleat(1.0, c.tie_z).0;
    let (cx, aw) = (0.5 * (xi + c.outer) - c.hinge.x, 0.5 * (xi - c.outer).abs() + 0.012);
    let ad = c.fold_depth(c.tie_z, 4 * k + 1) + 0.010;
    let path: Vec<DVec3> = linspace_open(0.0, TAU, 40)
        .into_iter()
        .map(|a| DVec3::new(cx + aw * a.cos(), ad * a.sin(), c.tie_z - c.hinge.z))
        .collect();
    let section = [(-0.0035, -0.028), (0.0, -0.028), (0.0, 0.028), (-0.0035, 0.028)].map(DVec2::from);
    // a ring sweep repeats its first section: weld the seam
    let tie = outward(sweep(&path, &section, SweepOpts { closed: true, mat: mat("gilt"), ..Default::default() }).weld(1e-7));
    let tassel = c.tassel.as_ref().map(|p| plate_mesh(p, seed + 7)).unwrap_or_default();
    let out = merge([&sheet, &tie, &tassel]);
    flex.resize(out.v.len(), -c.billow(c.tie_z)); // the band rides the tie
    (out, flex)
}

/// The proscenium with its valance (the carrier's frame) and its flex shape: how far each vertex moves along y at value 1.
pub fn proscenium_mesh(part: &Part, seed: u64) -> (Mesh, Vec<f64>) {
    let m = part_mesh(part, seed);
    let flex = match part.special.flex_height {
        Some(height) => m.v.iter().map(|p| -pt::proscenium_flex(p.z, height)).collect(),
        None => vec![0.0; m.v.len()],
    };
    (m, flex)
}
