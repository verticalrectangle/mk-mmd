//! Pictures printed on card and cut out round their figure (`core/paper_theatre_stage.py`: `card_outline`, `card_uv`,
//! `on_card`; `sets/paper_theatre_parts.py`: `card_mesh`; `sets/paper_theatre.py`: `_print`; `props/paper_office.py`:
//! `_picture`), and a hanamaru's stroke (`core/paper_theatre_office.py`). Grade A for the outlines' point counts, B for
//! positions.
use crate::kit::{Kit, Mat, Pixels};
use crate::paper_theatre::{Grid, Plate, ccw, polygon_area, resample};
use crate::paper_theatre_parts::plate_mesh;
use anyhow::{Context, Result, bail};
use glam::{DVec2, DVec3};
use mk_base::colour::srgb_to_linear;
use mk_base::np::{arange, linspace, mean_rows};
use mk_geo::Mesh;
use mk_mat::sets::paper_theatre as mats;
use rayon::prelude::*;
use std::f64::consts::TAU;
use std::path::{Path, PathBuf};

/// The white card left round a picture's figure when it is cut out.
const RIM: f64 = 0.006;
/// The lattice its outline is drawn on.
const PX: f64 = 0.004;

/// A picture: RGBA in display space, rows from the top.
#[derive(Clone, Debug, PartialEq)]
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[f64; 4]>,
}

impl Picture {
    /// The picture file, a relative path in the project's folder; `prop` names the prop in the message of a missing one.
    pub fn read(k: &Kit, path: &str, prop: &str) -> Result<Picture> {
        Picture::load(&locate(k, path), &format!("{prop}: picture"))
    }

    /// The picture file; the message of a missing one begins with `what`.
    pub fn load(path: &Path, what: &str) -> Result<Picture> {
        if !mk_base::reads::is_file(path) {
            bail!("{what} {} does not exist", path.display());
        }
        let img = mk_base::picture::open(path).with_context(|| format!("{what} {}", path.display()))?.into_rgba8();
        let px = img.pixels().map(|p| p.0.map(|v| f64::from(f32::from(v) / 255.0))).collect();
        Ok(Picture { w: img.width() as usize, h: img.height() as usize, px })
    }

    /// Where its figure is.
    pub fn figure(&self) -> Mask {
        Mask { w: self.w, h: self.h, on: self.px.iter().map(|p| p[3] > 0.5).collect() }
    }

    /// Printed on card of the colour `paper` (display space): its colours laid over the card's by its alpha, opaque, so the
    /// card's rim round the figure is the card's own paper.
    pub fn on_card(&self, paper: [f64; 3]) -> Picture {
        let lay = |p: &[f64; 4]| {
            let c = |i: usize| p[i] * p[3] + paper[i] * (1.0 - p[3]);
            [c(0), c(1), c(2), 1.0]
        };
        Picture { w: self.w, h: self.h, px: self.px.iter().map(lay).collect() }
    }

    /// uv of a card's point in its frame (x across from her axis, z up from the bottom edge) on this picture.
    pub fn uv(&self, p: DVec3, scale: f64, axis: f64) -> DVec2 {
        DVec2::new(((axis + p.x / scale) / self.w as f64).clamp(0.0, 1.0), (p.z / (scale * self.h as f64)).clamp(0.0, 1.0))
    }

    /// The material `name` of this picture printed on card (its image has the same name), over the mesh's UV map.
    pub fn print(&self, k: &mut Kit, name: &str) -> Mat {
        let rows = self.px.chunks_exact(self.w).rev().flatten().map(|p| p.map(|v| v as f32)).collect();
        k.image(name, [self.w as u32, self.h as u32], Pixels::Rounded(rows), "sRGB");
        let [r, g, b, _] = mean_rows(&self.px);
        k.material(mats::print(name, name, [r, g, b].map(srgb_to_linear)))
    }
}

/// Where a file the user named is: a relative path is in the project's folder, `~/` the home folder.
pub fn locate(k: &Kit, path: &str) -> PathBuf {
    let home = || std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
    let path = path.strip_prefix("~/").map_or_else(|| PathBuf::from(path), |p| home().join(p));
    k.project.as_deref().unwrap_or(Path::new("")).join(path)
}

/// Which pixels are a figure's, rows from the top.
#[derive(Clone, Debug)]
pub struct Mask {
    pub w: usize,
    pub h: usize,
    pub on: Vec<bool>,
}

impl Mask {
    pub fn at(&self, row: usize, col: usize) -> bool {
        self.on[row * self.w + col]
    }

    /// Its figure's columns and rows, the first and the last of each; none when it is empty.
    pub fn bounds(&self) -> Option<([usize; 2], [usize; 2])> {
        let rows: Vec<usize> = (0..self.h).filter(|r| self.on[r * self.w..][..self.w].contains(&true)).collect();
        let (first, last) = (*rows.first()?, *rows.last()?);
        let some = |c: &usize| rows.iter().any(|r| self.at(*r, *c));
        Some(([(0..self.w).find(some)?, (0..self.w).rfind(some)?], [first, last]))
    }

    /// (metres a pixel, the axis's column) of a picture whose figure is `height` m from the bottom edge to its top, its axis
    /// the middle of its columns; none when it is empty.
    pub fn scale(&self, height: f64) -> Option<(f64, f64)> {
        let ([c0, c1], [r0, _]) = self.bounds()?;
        Some((height / (self.h - r0) as f64, 0.5 * (c0 + c1 + 1) as f64))
    }

    fn mirrored(&self) -> Mask {
        Mask { on: self.on.chunks_exact(self.w).flat_map(|r| r.iter().rev().copied()).collect(), ..*self }
    }

    /// Grown by `k` pixels all round into a margin of `k` (an octagon: steps across and diagonal in turn).
    fn grown(&self, k: usize) -> Mask {
        let (w, h) = (self.w + 2 * k, self.h + 2 * k);
        let mut m = vec![false; w * h];
        for (r, row) in self.on.chunks_exact(self.w).enumerate() {
            m[(r + k) * w + k..][..self.w].copy_from_slice(row);
        }
        let mut n = m.clone();
        for i in 0..k {
            n.par_chunks_exact_mut(w).enumerate().for_each(|(r, out)| {
                let own = &m[r * w..][..w];
                out.copy_from_slice(own);
                let mut join = |row: &[bool], side: bool, mid: bool| {
                    if mid {
                        out.iter_mut().zip(row).for_each(|(o, a)| *o |= *a);
                    }
                    if side {
                        out[1..].iter_mut().zip(row).for_each(|(o, a)| *o |= *a);
                        out.iter_mut().zip(&row[1..]).for_each(|(o, a)| *o |= *a);
                    }
                };
                join(own, true, false);
                if r > 0 {
                    join(&m[(r - 1) * w..][..w], i % 2 == 1, true);
                }
                if r + 1 < h {
                    join(&m[(r + 1) * w..][..w], i % 2 == 1, true);
                }
            });
            std::mem::swap(&mut m, &mut n);
        }
        Mask { w, h, on: m }
    }

    /// Its value at a fractional row and column, 0 outside.
    fn sample(&self, row: f64, col: f64) -> f64 {
        let near = |x: f64, n: usize| {
            let x = (x + 1.0).clamp(0.0, n as f64 + 0.999);
            (x as usize, x - x.floor())
        };
        let ((i, fr), (j, fc)) = (near(row, self.h), near(col, self.w));
        let at = |i: usize, j: usize| {
            let (i, j) = (i.min(self.h + 1), j.min(self.w + 1));
            f64::from(i > 0 && i <= self.h && j > 0 && j <= self.w && self.at(i - 1, j - 1))
        };
        at(i, j) * (1.0 - fr) * (1.0 - fc) + at(i + 1, j) * fr * (1.0 - fc) + at(i, j + 1) * (1.0 - fr) * fc + at(i + 1, j + 1) * fr * fc
    }
}

/// A picture card's outline in metres, counter-clockwise, x = 0 on the figure's axis and z = 0 on the bottom edge: round the
/// front picture's figure and the back's mirrored (None: the same figure seen from behind), grown by a rim of white card all
/// round but along the bottom edge. `scale`: metres a pixel, `axis` the column of the figure's vertical axis.
pub fn card_outline(front: &Mask, back: Option<&Mask>, scale: f64, axis: f64) -> Result<Vec<DVec2>> {
    card_outline_rim(front, back, scale, axis, RIM)
}

/// [`card_outline`] with `rim` m of white card (0: cut on the figure's edge).
pub fn card_outline_rim(front: &Mask, back: Option<&Mask>, scale: f64, axis: f64, rim: f64) -> Result<Vec<DVec2>> {
    let mut both = front.clone();
    if let Some(back) = back {
        if (front.w, front.h) != (back.w, back.h) {
            bail!("the front picture is {} x {} px, the back {} x {}: they are cut as one card", front.w, front.h, back.w, back.h);
        }
        both.on.iter_mut().zip(back.mirrored().on).for_each(|(a, b)| *a |= b);
    }
    let k = (rim / scale).ceil() as usize;
    let mut m = both.grown(k);
    m.on[(front.h + k) * m.w..].fill(false); // nothing under the bottom edge
    let (h, w, margin) = (front.h as f64, front.w as f64, k as f64);
    let xs = arange(-(axis + margin) * scale - 3.0 * PX, (w + margin - axis) * scale + 3.0 * PX, PX);
    let zs = arange(-3.0 * PX, (h + margin) * scale + 3.0 * PX, PX);
    let f = zs.iter().flat_map(|z| {
        let row = h + margin - z / scale - 0.5;
        let m = &m;
        xs.iter().map(move |x| m.sample(row, axis + margin + x / scale - 0.5) - 0.5)
    }).collect();
    let mut best: Option<(f64, Vec<DVec2>)> = None;
    for l in (Grid { xs, zs, f }).contours() {
        let area = polygon_area(&l).abs();
        if best.as_ref().is_none_or(|b| area > b.0) {
            best = Some((area, l));
        }
    }
    let Some((_, l)) = best else { bail!("a picture's figure came out empty") };
    Ok(resample(&ccw(&l), 0.006))
}

/// A card that shows a picture front and back: the plate cut and rolled as any, its faces toward -y material 0, toward +y
/// material 1, its cut edge 2; uv per vertex from `front` on the front's points and `back` on the back's.
pub fn card_mesh(plate: &Plate, seed: u64, front: impl Fn(DVec3) -> DVec2, back: impl Fn(DVec3) -> DVec2) -> Mesh {
    let mut m = plate_mesh(plate, seed);
    let middle = plate.y + 0.5 * plate.thick;
    m.uv = Some(m.v.iter().map(|&p| if p.y < middle { front(p) } else { back(p) }).collect());
    let side = |a: u32, b: u32, c: u32| {
        let [a, b, c] = [a, b, c].map(|i| m.v[i as usize]);
        let n = (b - a).cross(c - a);
        let y = n.y / n.length().max(1e-12);
        if y < -0.7 { 0 } else if y > 0.7 { 1 } else { 2 }
    };
    m.qm = m.q.iter().map(|f| side(f[0], f[1], f[2])).collect();
    m.tm = m.t.iter().map(|f| side(f[0], f[1], f[2])).collect();
    m
}

/// A hanamaru about the origin, `r` its outer reach: a spiral of three turns drawn out from the middle that runs on into a
/// ring of eight petal loops (an epitrochoid), one stroke of a pen.
pub fn hanamaru(r: f64) -> Vec<DVec2> {
    const TURNS: f64 = 3.0;
    const PETALS: usize = 8;
    let end = TAU * TURNS;
    let spiral = linspace(0.0, end, (90.0 * TURNS) as usize).into_iter()
        .map(|a| DVec2::from_angle(a) * (0.12 * r + 0.42 * r * a / end));
    let petals = linspace(0.0, TAU, 64 * PETALS).into_iter()
        .map(|b| DVec2::from_angle(b) * (0.7 * r) + DVec2::from_angle((PETALS + 1) as f64 * b) * (0.3 * r));
    // the ring's first point twice: the stroke rests where it joins
    let join = DVec2::X * r;
    spiral.chain([join]).chain(petals).collect()
}
