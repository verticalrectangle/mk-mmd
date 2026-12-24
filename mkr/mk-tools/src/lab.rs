//! What the review page asks of a model and of a lab sheet (`mk model lab`: views of a model to scale, its layout beside it as
//! JSON): a stroke drawn over a sheet in millimetres on the model, and where a plane cuts a mesh. Grade B.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{DMat3, DVec2, DVec3};
use mk_base::np;
use rayon::prelude::*;
use serde_json::{Value, json};

use crate::common::{items, round, stem};

pub const POSES: [&str; 8] = ["rest", "relaxed", "curled", "fist", "spread", "arms_down", "tpose", "sit"];
pub const REGIONS: [&str; 6] = ["body", "head", "hand", "foot", "arm", "leg"];

/// A sheet's background where its layout does not say.
const BG: [f64; 3] = [222.0, 224.0, 230.0];

fn vec3(v: &Value) -> Option<DVec3> {
    let v: Vec<f64> = items(v).iter().map(Value::as_f64).collect::<Option<_>>()?;
    <[f64; 3]>::try_from(v).ok().map(DVec3::from)
}

/// One view of a model on a sheet.
pub struct Cell<'a> {
    pub about: &'a Value,
    /// x, y, w, h on the sheet (px)
    corner: DVec2,
    size: DVec2,
    centre: DVec3,
    right: DVec3,
    up: DVec3,
    /// Where the region begins and the way it runs.
    pub origin: DVec3,
    pub axis: DVec3,
    px_per_m: f64,
}

impl<'a> Cell<'a> {
    fn of(layout: &Value, about: &'a Value) -> Option<Cell<'a>> {
        let b: Vec<f64> = items(&about["box"]).iter().filter_map(Value::as_f64).collect();
        let &[x, y, w, h] = b.as_slice() else { return None };
        let v = |k: &str| vec3(&about[k]);
        Some(Cell {
            about,
            corner: DVec2::new(x, y),
            size: DVec2::new(w, h),
            centre: v("centre")?,
            right: v("right")?,
            up: v("up")?,
            origin: v("origin")?,
            axis: v("axis")?,
            px_per_m: layout["px_per_m"].as_f64()?,
        })
    }

    fn holds(&self, p: DVec2) -> bool {
        let q = p - self.corner;
        q.cmpge(DVec2::ZERO).all() && q.cmplt(self.size).all()
    }

    /// The point of the model's space at a pixel of the sheet, on the plane of the view through its centre.
    pub fn world(&self, p: DVec2) -> DVec3 {
        let q = p - self.corner;
        let (x, y) = ((q.x - self.size.x / 2.0) / self.px_per_m, (self.size.y / 2.0 - q.y) / self.px_per_m);
        self.centre + x * self.right + y * self.up
    }
}

/// The cell of a sheet that holds most of the pixels `points`, and which of them.
pub fn sheet_cell<'a>(layout: &'a Value, points: &[DVec2]) -> Option<(Cell<'a>, Vec<DVec2>)> {
    let mut best: Option<(Cell, Vec<DVec2>)> = None;
    for c in items(&layout["cells"]).iter().filter_map(|c| Cell::of(layout, c)) {
        let inside: Vec<DVec2> = points.iter().copied().filter(|p| c.holds(*p)).collect();
        if best.as_ref().is_none_or(|b| inside.len() > b.1.len()) {
            best = Some((c, inside));
        }
    }
    best
}

/// Whether each pixel of a cell shows the model: from the sheet's mask, else from the sheet itself, the pale insides the
/// outline encloses with it.
fn silhouette(sheet: &Path, layout: &Value, c: &Cell) -> Result<Vec<bool>> {
    let (x, y) = (c.corner.x as u32, c.corner.y as u32);
    let (w, h) = (c.size.x as usize, c.size.y as usize);
    let mask = sheet.with_file_name(format!("{}.mask.png", stem(sheet)));
    let at = |i: usize| (x + (i % w) as u32, y + (i / w) as u32);
    let fits = |im: &image::DynamicImage| x as usize + w <= im.width() as usize && y as usize + h <= im.height() as usize;
    if mask.is_file() {
        let im = crate::draw::open(&mask)?;
        if !fits(&im) {
            bail!("{} is smaller than its sheet", mask.display());
        }
        let im = im.into_luma8();
        return Ok((0..w * h).map(|i| im.get_pixel(at(i).0, at(i).1)[0] > 127).collect());
    }
    let im = crate::draw::open(sheet)?;
    if !fits(&im) {
        bail!("{} is smaller than its layout", sheet.display());
    }
    let im = im.into_rgb8();
    let bg = vec3(&layout["bg"]).map_or(BG, |v| v.to_array());
    let differs = |i: usize| {
        let p = im.get_pixel(at(i).0, at(i).1);
        (0..3).any(|k| (p[k] as f64 - bg[k]).abs() > 12.0)
    };
    let drawn: Vec<bool> = (0..w * h).map(differs).collect();
    // closed over gaps of a pixel or two; past the picture's edge there is nothing either way
    let around = |m: &[bool], want: bool| -> Vec<bool> {
        let near = |i: usize| {
            let (cx, cy) = (i % w, i / w);
            let mut rows = cy.saturating_sub(1)..(cy + 2).min(h);
            rows.any(|y| (cx.saturating_sub(1)..(cx + 2).min(w)).any(|x| m[y * w + x] == want))
        };
        (0..w * h).map(|i| near(i) == want).collect()
    };
    let mut sil = around(&around(&drawn, true), false);
    // what the corner's colour does not reach is inside
    let from = sil[0];
    let mut reached = vec![false; w * h];
    let mut todo = vec![0usize];
    reached[0] = true;
    while let Some(i) = todo.pop() {
        let (cx, cy) = (i % w, i / w);
        let next = [(cx > 0, i.wrapping_sub(1)), (cx + 1 < w, i + 1), (cy > 0, i.wrapping_sub(w)), (cy + 1 < h, i + w)];
        for j in next.into_iter().filter(|n| n.0).map(|n| n.1) {
            if sil[j] == from && !reached[j] {
                reached[j] = true;
                todo.push(j);
            }
        }
    }
    sil.iter_mut().zip(reached).for_each(|(s, r)| *s |= !r);
    Ok(sil)
}

/// The direction points spread most along: the eigenvector of the largest eigenvalue of their covariance (Jacobi).
fn main_axis(points: &[DVec3]) -> DVec3 {
    let mut m = points.iter().fold(DMat3::ZERO, |m, p| m + DMat3::from_cols(*p * p.x, *p * p.y, *p * p.z));
    let mut v = DMat3::IDENTITY;
    for _ in 0..32 {
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let off = m.col(j)[i];
            if off == 0.0 {
                continue;
            }
            let k = (m.col(j)[j] - m.col(i)[i]) / (2.0 * off);
            let t = k.signum() / (k.abs() + (k * k + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            let mut r = DMat3::IDENTITY;
            r.col_mut(i)[i] = c;
            r.col_mut(j)[j] = c;
            r.col_mut(j)[i] = s;
            r.col_mut(i)[j] = -s;
            m = r.transpose() * m * r;
            v *= r;
        }
    }
    let largest = (0..3).max_by(|a, b| m.col(*a)[*a].total_cmp(&m.col(*b)[*b])).unwrap_or(0);
    v.col(largest)
}

/// A stroke given as pixels of a sheet, in any order, in model space: the cell it is on, how long it is, and every two
/// millimetres how far it runs inside the model's outline (trim), or outside it (add).
pub fn trace_points(points: &[DVec2], sheet: &Path, layout: &Value) -> Result<Value> {
    const STEP_MM: f64 = 2.0;
    let found = sheet_cell(layout, points).filter(|(_, inside)| inside.len() as f64 >= 0.5 * points.len() as f64);
    let Some((cell, inside)) = found.filter(|f| !f.1.is_empty()) else { bail!("the line is not on one cell of the sheet") };
    let sil = silhouette(sheet, layout, &cell).with_context(|| format!("cannot read {}", sheet.display()))?;
    let (w, h) = (cell.size.x as usize, cell.size.y as usize);
    let outside: Vec<bool> = sil.iter().map(|s| !s).collect();
    let (within, beyond) =
        (mkr_post::fx::cv::distance(&outside, w, h).0, mkr_post::fx::cv::distance(&sil, w, h).0);
    let inset: Vec<f64> = inside
        .iter()
        .map(|p| {
            let q = (*p - cell.corner).round_ties_even_clamped(w, h);
            let d = if sil[q] { within[q] } else { -beyond[q] };
            d as f64 / cell.px_per_m * 1000.0
        })
        .collect();
    let world: Vec<DVec3> = inside.iter().map(|p| cell.world(*p)).collect();
    let mean = world.iter().sum::<DVec3>() / world.len() as f64;
    let axis = main_axis(&world.iter().map(|p| *p - mean).collect::<Vec<_>>());
    let mut along: Vec<f64> = world.iter().map(|p| (*p - mean).dot(axis)).collect();
    // the first of equals, as numpy's argmax and argmin
    let first = |better: fn(f64, f64) -> bool, along: &[f64]| {
        (1..along.len()).fold(0, |b, i| if better(along[i], along[b]) { i } else { b })
    };
    let (far, near) = (first(|a, b| a > b, &along), first(|a, b| a < b, &along));
    if (world[far] - world[near]).dot(cell.axis) < 0.0 {
        // the stroke runs the way the region's axis runs
        along.iter_mut().for_each(|a| *a = -*a);
    }
    let start = along.iter().copied().fold(f64::INFINITY, f64::min);
    along.iter_mut().for_each(|a| *a -= start);
    let length = along.iter().copied().fold(0.0, f64::max);
    let step = STEP_MM / 1000.0;
    let mut samples = Vec::new();
    for k in 0..(length / step) as usize + 1 {
        let (from, to) = (k as f64 * step, (k as f64 + 1.0) * step);
        let here: Vec<usize> = (0..along.len()).filter(|i| from <= along[*i] && along[*i] < to).collect();
        if here.len() < 2 {
            continue;
        }
        let p = here.iter().map(|i| world[*i]).sum::<DVec3>() / here.len() as f64;
        let insets: Vec<f64> = here.iter().map(|i| inset[*i]).collect();
        samples.push(json!({"along_mm": round((k as f64 + 0.5) * STEP_MM, 1),
                            "region_mm": round((p - cell.origin).dot(cell.axis) * 1000.0, 1),
                            "inset_mm": round(np::median(&insets), 2), "point": p.to_array().map(|v| round(v, 5))}));
    }
    let of = |f: fn(f64, f64) -> f64, from: f64| round(inset.iter().copied().fold(from, f), 2);
    let a = cell.about;
    Ok(json!({"cell": a["label"], "model": a["model"], "pose": a["pose"], "view": a["view"], "points": inside.len(),
              "length_mm": round(length * 1000.0, 1),
              "inset_mm": {"max": of(f64::max, f64::NEG_INFINITY), "mean": round(np::mean(&inset), 2),
                           "min": of(f64::min, f64::INFINITY)},
              "samples": samples,
              "note": "inset_mm > 0: the line runs inside the outline by that much (trim); < 0: outside it (add)"}))
}

trait Nearest {
    /// The index of the pixel of a picture nearest to a place.
    fn round_ties_even_clamped(self, w: usize, h: usize) -> usize;
}

impl Nearest for DVec2 {
    fn round_ties_even_clamped(self, w: usize, h: usize) -> usize {
        let at = |v: f64, n: usize| v.round_ties_even().clamp(0.0, n as f64 - 1.0) as usize;
        at(self.y, h) * w + at(self.x, w)
    }
}

// --------------------------------------------------------------------------------------------------------- sections
/// One vertex for those at one place (split where the texture's edges run), numbered by their places.
pub fn welded(v: &[DVec3]) -> Vec<u32> {
    const TOL: f64 = 1e-5;
    let key = |p: &DVec3| p.to_array().map(|c| (c / TOL).round_ties_even() as i64);
    let mut order: Vec<([i64; 3], u32)> = v.par_iter().enumerate().map(|(i, p)| (key(p), i as u32)).collect();
    order.par_sort_unstable();
    let mut out = vec![0; v.len()];
    let mut id = 0;
    for (i, (k, at)) in order.iter().enumerate() {
        if i > 0 && order[i - 1].0 != *k {
            id += 1;
        }
        out[*at as usize] = id;
    }
    out
}

/// A loop where a plane cuts a mesh.
pub struct Loop {
    pub segments: Vec<[DVec3; 2]>,
    pub centroid: DVec3,
    pub perimeter: f64,
    /// `false` for a chain with loose ends: the cut through a sheet (a skirt, a frill).
    pub closed: bool,
}

/// The loops where the plane through `p` with normal `d` cuts the triangles, in the order of their first cut edge.
pub fn sections(v: &[DVec3], t: &[[u32; 3]], p: DVec3, d: DVec3, weld: &[u32]) -> Vec<Loop> {
    let n = d.normalize_or_zero();
    let side: Vec<f64> = v
        .iter()
        .map(|q| {
            let s = (*q - p).dot(n);
            if s == 0.0 { 1e-12 } else { s }
        })
        .collect();
    let mut cuts: Vec<([(u32, u32); 2], [DVec3; 2])> = Vec::new();
    for t in t {
        let t = t.map(|i| i as usize);
        let mut ends = [((0, 0), DVec3::ZERO); 2];
        let mut n = 0;
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (sa, sb) = (side[a], side[b]);
            if sa * sb < 0.0 {
                let edge = (weld[a].min(weld[b]), weld[a].max(weld[b]));
                ends[n] = (edge, v[a] + sa / (sa - sb) * (v[b] - v[a]));
                n += 1;
            }
        }
        if n == 2 {
            cuts.push((ends.map(|e| e.0), ends.map(|e| e.1)));
        }
    }
    // the segments that meet at a cut edge are of one loop: each edge's root is the first edge of its loop
    let mut edges: Vec<(u32, u32)> = cuts.iter().flat_map(|c| c.0).collect();
    edges.sort_unstable();
    edges.dedup();
    let at = |e: &(u32, u32)| edges.binary_search(e).unwrap_or(0);
    let ends: Vec<[usize; 2]> = cuts.iter().map(|c| [at(&c.0[0]), at(&c.0[1])]).collect();
    let mut root: Vec<usize> = (0..edges.len()).collect();
    let mut meet = vec![0u32; edges.len()];
    fn find(root: &mut [usize], mut i: usize) -> usize {
        while root[i] != i {
            root[i] = root[root[i]];
            i = root[i];
        }
        i
    }
    for &[a, b] in &ends {
        meet[a] += 1;
        meet[b] += 1;
        let (a, b) = (find(&mut root, a), find(&mut root, b));
        root[a.max(b)] = a.min(b);
    }
    let mut loops: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, e) in ends.iter().enumerate() {
        loops.entry(find(&mut root, e[0])).or_default().push(i);
    }
    let made = loops.into_values().map(|of| {
        let segments: Vec<[DVec3; 2]> = of.iter().map(|i| cuts[*i].1).collect();
        let sum = segments.iter().map(|s| s[0]).sum::<DVec3>() + segments.iter().map(|s| s[1]).sum::<DVec3>();
        Loop {
            centroid: sum / (2 * segments.len()) as f64,
            perimeter: segments.iter().map(|s| s[0].distance(s[1])).sum(),
            closed: of.iter().all(|i| ends[*i].iter().all(|e| meet[*e] == 2)),
            segments,
        }
    });
    made.collect()
}

/// Which loop to measure at `target`: the smallest closed one that encloses it in the cutting plane, so a limb is measured on
/// its skin and not on the sleeve or skirt around it; else the loop whose centre is nearest.
pub fn nearest(loops: &[Loop], target: DVec3, d: DVec3) -> Option<usize> {
    let d = d.normalize_or_zero();
    let e1 = d.cross(if d.x.abs() < 0.9 { DVec3::X } else { DVec3::Y }).normalize_or_zero();
    let e2 = d.cross(e1);
    // a ray along e1 crosses the loop's segments an odd number of times
    let encloses = |l: &Loop| {
        let crossed = l.segments.iter().filter(|[a, b]| {
            let (a, b) = (*a - target, *b - target);
            let (ax, ay, bx, by) = (a.dot(e1), a.dot(e2), b.dot(e1), b.dot(e2));
            (ay > 0.0) != (by > 0.0) && ax - ay * (bx - ax) / (by - ay) > 0.0
        });
        crossed.count() % 2 == 1
    };
    let least = |of: &mut dyn Iterator<Item = (usize, f64)>| {
        of.fold(None, |b: Option<(usize, f64)>, x| if b.is_none_or(|b| x.1 < b.1) { Some(x) } else { b }).map(|b| b.0)
    };
    let closed = loops.iter().enumerate().filter(|(_, l)| l.closed && encloses(l));
    least(&mut closed.map(|(i, l)| (i, l.perimeter))).or_else(|| {
        let off = |l: &Loop| {
            let v = l.centroid - target;
            (v - v.dot(d) * d).length()
        };
        least(&mut loops.iter().enumerate().map(|(i, l)| (i, off(l))))
    })
}
