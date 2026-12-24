//! The surface of a field: where a function of space is 0 (below it inside, above it outside). For forms given by a formula, for
//! solids melted together, and for solids whose surfaces are too tangled to be cut along each other.
//!
//! Dual contouring: a vertex in every cell the surface runs through, where the surface's planes there meet best, so edges and
//! corners stay sharp. A cell that several sheets run through gets a vertex for each, so the surface is always closed.

use crate::geo::Faces;
use crate::poly::Poly;
use anyhow::{Result, ensure};
use glam::{DMat3, DVec3};
use rayon::prelude::*;

/// The corners of a cell: bit 0 is x, bit 1 y, bit 2 z.
const EDGES: [[usize; 2]; 12] =
    [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

/// A cell's faces: four corners in turn, and the edges between them.
const SIDES: [([usize; 4], [usize; 4]); 6] = [
    ([0, 1, 3, 2], [0, 5, 1, 4]),
    ([4, 5, 7, 6], [2, 7, 3, 6]),
    ([0, 1, 5, 4], [0, 9, 2, 8]),
    ([2, 3, 7, 6], [1, 11, 3, 10]),
    ([0, 2, 6, 4], [4, 10, 6, 8]),
    ([1, 3, 7, 5], [5, 11, 7, 9]),
];

/// The surface `f` = 0 in the box lo..hi, from cells of size `cell`. rate: how much `f` changes at most over a metre, when that is
/// known (a distance: 1): what lies far from the surface is passed over then. A surface that runs out of the box is closed along its
/// sides, at the box itself.
pub fn contour(f: &(dyn Fn(DVec3) -> f64 + Sync), lo: DVec3, hi: DVec3, cell: f64, rate: Option<f64>) -> Result<Poly> {
    let size = hi - lo;
    ensure!(size.min_element() > 0.0 && size.is_finite(), "a field needs a box with some size in x, y and z");
    ensure!(cell > 0.0, "the cells of a field must be larger than 0");
    let count = (size / cell).ceil();
    let cells = count.x * count.y * count.z;
    ensure!(cells < 3e8, "cells of {cell} m make {cells:.0} in that box, at most 300 000 000");
    // samples on the box's sides, so that what runs out of it thinner than a cell is seen there, and a layer outside
    let n = [count.x as usize + 3, count.y as usize + 3, count.z as usize + 3];
    let (middle, half) = ((lo + hi) / 2.0, size / 2.0 + 1e-6 * cell);
    let step = size / count;
    let cell = step.min_element();
    let start = lo - step;
    let at = |i: usize, j: usize, k: usize| start + DVec3::new(i as f64, j as f64, k as f64) * step;
    let last = [n[0] - 1, n[1] - 1, n[2] - 1];
    let id = |i: usize, j: usize, k: usize| (k * n[1] + j) * n[0] + i;
    let f = &|p: DVec3| {
        let side = ((p - middle).abs() - half).max_element();
        if side > 0.0 {
            return side;
        }
        let v = f(p);
        if v < side { side } else { v }
    };
    let mut values = vec![0.0f64; n[0] * n[1] * n[2]];
    // blocks of samples: one whose middle is farther from 0 than its corners can bring it is all on one side
    const BLOCK: usize = 4;
    let layer = n[0] * n[1];
    values.par_chunks_mut(layer * BLOCK).enumerate().for_each(|(b, slab)| {
        let (k0, deep) = (b * BLOCK, slab.len() / layer);
        for j0 in (0..n[1]).step_by(BLOCK) {
            for i0 in (0..n[0]).step_by(BLOCK) {
                let (i1, j1) = ((i0 + BLOCK).min(n[0]), (j0 + BLOCK).min(n[1]));
                let whole = rate.and_then(|rate| {
                    let (p, q) = (at(i0, j0, k0), at(i1 - 1, j1 - 1, k0 + deep - 1));
                    let v = f((p + q) / 2.0);
                    (v.abs() > rate * p.distance(q) / 2.0).then_some(v)
                });
                for k in 0..deep {
                    for j in j0..j1 {
                        for i in i0..i1 {
                            slab[k * layer + j * n[0] + i] = whole.unwrap_or_else(|| f(at(i, j, k0 + k)));
                        }
                    }
                }
            }
        }
    });
    ensure!(values.iter().all(|v| !v.is_nan()), "the field is not a number somewhere in the box");
    let inside = |v: f64| v < 0.0;

    // where the surface crosses the grid's edges, once for each: layer by layer, in the order of (corner, axis)
    let crossings: Vec<Vec<(u32, DVec3, DVec3)>> = (0..n[2])
        .into_par_iter()
        .map(|k| {
            let mut out = Vec::new();
            for j in 0..n[1] {
                for i in 0..n[0] {
                    let a = values[id(i, j, k)];
                    for (axis, end) in [(i + 1, j, k), (i, j + 1, k), (i, j, k + 1)].into_iter().enumerate() {
                        if end.0 > last[0] || end.1 > last[1] || end.2 > last[2] {
                            continue;
                        }
                        let b = values[id(end.0, end.1, end.2)];
                        if inside(a) != inside(b) {
                            let (p, m) = crossing(f, at(i, j, k), at(end.0, end.1, end.2), a, b, cell);
                            out.push((((j * n[0] + i) * 3 + axis) as u32, p, m));
                        }
                    }
                }
            }
            out
        })
        .collect();

    // the vertices of each cell, slab by slab; which of them each of its edges belongs to
    type Slab = (Vec<DVec3>, Vec<(u32, [u8; 12])>);
    let slabs: Vec<Slab> = (0..last[2])
        .into_par_iter()
        .map(|k| {
            let (mut v, mut of) = (Vec::new(), Vec::new());
            for j in 0..last[1] {
                for i in 0..last[0] {
                    let corner = |c: usize| (i + (c & 1), j + (c >> 1 & 1), k + (c >> 2));
                    let value = |c: usize| {
                        let (x, y, z) = corner(c);
                        values[id(x, y, z)]
                    };
                    let w: [f64; 8] = std::array::from_fn(value);
                    let mask = (0..8).fold(0u32, |m, c| m | (inside(w[c]) as u32) << c);
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let sheet = sheets(mask);
                    let sheets = sheet.iter().filter(|s| **s != u8::MAX).max().map_or(0, |m| *m as usize + 1);
                    for s in 0..sheets {
                        let mut planes: Vec<(DVec3, DVec3)> = Vec::with_capacity(12);
                        for e in (0..12).filter(|&e| sheet[e] as usize == s) {
                            let (x, y, z) = corner(EDGES[e][0]);
                            let key = ((y * n[0] + x) * 3 + e / 4) as u32;
                            if let Ok(at) = crossings[z].binary_search_by_key(&key, |c| c.0) {
                                planes.push((crossings[z][at].1, crossings[z][at].2));
                            }
                        }
                        v.push(meeting(&planes, at(i, j, k), at(i + 1, j + 1, k + 1)));
                    }
                    of.push((((j * n[0]) + i) as u32, sheet));
                }
            }
            (v, of)
        })
        .collect();

    // number them, and a quad round every edge of the grid the surface crosses
    let mut poly = Poly::default();
    let mut index: Vec<std::collections::HashMap<u32, (u32, [u8; 12])>> = Vec::with_capacity(slabs.len());
    for (v, of) in slabs {
        let mut first = poly.v.len() as u32;
        poly.v.extend_from_slice(&v);
        let mut map = std::collections::HashMap::with_capacity(of.len());
        for (cell, sheet) in of {
            let count = sheet.iter().filter(|s| **s != u8::MAX).max().map_or(0, |m| *m as u32 + 1);
            map.insert(cell, (first, sheet));
            first += count;
        }
        index.push(map);
    }
    let vertex = |i: usize, j: usize, k: usize, edge: usize| {
        let (first, sheet) = index[k][&((j * n[0] + i) as u32)];
        first + sheet[edge] as u32
    };
    let mut faces = Faces::default();
    for k in 0..n[2] {
        for j in 0..n[1] {
            for i in 0..n[0] {
                let a = inside(values[id(i, j, k)]);
                // along x, y, z: the four cells round the edge, counter-clockwise seen from its far end
                if i < last[0] && a != inside(values[id(i + 1, j, k)]) {
                    let q = [vertex(i, j, k, 0), vertex(i, j - 1, k, 1), vertex(i, j - 1, k - 1, 3), vertex(i, j, k - 1, 2)];
                    faces.push(if a { q } else { [q[3], q[2], q[1], q[0]] });
                }
                if j < last[1] && a != inside(values[id(i, j + 1, k)]) {
                    let q = [vertex(i, j, k, 4), vertex(i, j, k - 1, 6), vertex(i - 1, j, k - 1, 7), vertex(i - 1, j, k, 5)];
                    faces.push(if a { q } else { [q[3], q[2], q[1], q[0]] });
                }
                if k < last[2] && a != inside(values[id(i, j, k + 1)]) {
                    let q = [vertex(i, j, k, 8), vertex(i - 1, j, k, 9), vertex(i - 1, j - 1, k, 11), vertex(i, j - 1, k, 10)];
                    faces.push(if a { q } else { [q[3], q[2], q[1], q[0]] });
                }
            }
        }
    }
    let v = std::mem::take(&mut poly.v);
    Ok(Poly::new(v, faces).shaded(true))
}

/// Which sheet of the surface crosses each edge of a cell with these corners inside (none: 255). On a side with four crossings the
/// inside corners are kept apart: both cells beside it see the same.
fn sheets(mask: u32) -> [u8; 12] {
    let inside = |c: usize| mask >> c & 1 == 1;
    let mut group: [u8; 12] = std::array::from_fn(|e| if inside(EDGES[e][0]) != inside(EDGES[e][1]) { e as u8 } else { u8::MAX });
    let mut join = |a: usize, b: usize| {
        let (x, y) = (group[a], group[b]);
        group.iter_mut().filter(|g| **g == y && y != u8::MAX).for_each(|g| *g = x);
    };
    for (corners, edges) in SIDES {
        let crossed: Vec<usize> = (0..4).filter(|&k| inside(corners[k]) != inside(corners[(k + 1) % 4])).collect();
        match crossed[..] {
            [a, b] => join(edges[a], edges[b]),
            [..] if crossed.len() == 4 => {
                // round each inside corner: the edge before it and the one after
                (0..4).filter(|&k| inside(corners[k])).for_each(|k| join(edges[(k + 3) % 4], edges[k]));
            }
            _ => {}
        }
    }
    let mut names: Vec<u8> = Vec::with_capacity(4);
    group.map(|g| {
        if g == u8::MAX {
            return g;
        }
        names.iter().position(|n| *n == g).unwrap_or_else(|| {
            names.push(g);
            names.len() - 1
        }) as u8
    })
}

/// Where the surface crosses an edge, and its normal there.
fn crossing(f: &impl Fn(DVec3) -> f64, a: DVec3, b: DVec3, fa: f64, fb: f64, cell: f64) -> (DVec3, DVec3) {
    let (mut lo, mut hi, mut vlo, mut vhi) = (0.0, 1.0, fa, fb);
    let mut t = vlo / (vlo - vhi);
    for i in 0..12 {
        let v = f(a.lerp(b, t));
        if v.abs() < 1e-7 * cell {
            break;
        }
        if (v < 0.0) == (vlo < 0.0) { (lo, vlo) = (t, v) } else { (hi, vhi) = (t, v) }
        let guess = lo + (hi - lo) * vlo / (vlo - vhi);
        t = if i % 3 == 2 || !guess.is_finite() { (lo + hi) / 2.0 } else { guess };
    }
    let p = a.lerp(b, t);
    let h = cell * 1e-3;
    let slope = |d: DVec3| f(p + d * h) - f(p - d * h);
    (p, DVec3::new(slope(DVec3::X), slope(DVec3::Y), slope(DVec3::Z)).normalize_or((b - a).normalize()))
}

/// The point where planes (a point and a normal each) meet best, near the middle of the points, inside the cell lo..hi.
fn meeting(planes: &[(DVec3, DVec3)], lo: DVec3, hi: DVec3) -> DVec3 {
    let mid = planes.iter().map(|p| p.0).sum::<DVec3>() / planes.len() as f64;
    let (mut m, mut b) = (DMat3::ZERO, DVec3::ZERO);
    for (p, n) in planes {
        m += DMat3::from_cols(*n * n.x, *n * n.y, *n * n.z);
        b += *n * n.dot(*p - mid);
    }
    // held to the middle where the planes say nothing (a flat piece, a straight edge)
    let hold = 0.02 * planes.len() as f64;
    let inverse = (m + DMat3::from_diagonal(DVec3::splat(hold))).inverse();
    // the hold pulls an edge in: each round takes most of that back where the planes do say something
    let step = (0..8).fold(DVec3::ZERO, |step, _| step + inverse * (b - m * step));
    (mid + step).clamp(lo, hi)
}

/// The smaller of two distances, melted over `k` where they are near each other.
pub fn melt(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        return a.min(b);
    }
    let h = (1.0 - (a - b).abs() / k).max(0.0);
    a.min(b) - h * h * k / 4.0
}
