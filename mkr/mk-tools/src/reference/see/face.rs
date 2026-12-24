//! A face: 478 points, 52 expressions, and how the head is turned.

use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::{DMat3, DMat4, DVec3};

use super::{Finder, Grid, Looker, Mark, Picture, Rect, Smoother, bundle, sigmoid, turn_of};
use crate::nn::Engine;
use crate::nn::cpu::Cpu;

pub const POINTS: usize = 478;
pub const SHAPES: usize = 52;

/// The points the expressions are read from.
#[rustfmt::skip]
const TELLING: [u16; 146] = [
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39, 40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80, 81, 82,
    84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133, 136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157,
    158, 159, 160, 161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246, 249, 251, 263, 267, 269, 270,
    276, 282, 283, 284, 285, 288, 291, 293, 295, 296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382, 384, 385, 386, 387, 388, 389, 390, 397, 398,
    400, 402, 405, 409, 415, 454, 466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
];

/// A face in a picture.
pub struct Face {
    pub marks: Vec<Mark>,
    pub shapes: [f32; SHAPES],
    /// The head's place and turn (cm; x right, y up, z towards the viewer), rows first.
    pub head: [f32; 16],
}

/// A face as it is in one picture.
pub struct Found {
    pub marks: Vec<Mark>,
    shapes: [f32; SHAPES],
}

pub struct Faces {
    finder: Finder,
    looker: Looker,
    shapes: Cpu,
    sure: f32,
    /// Where the face will be in the next picture.
    pub next: Option<Rect>,
}

/// A face's points steadied over the pictures of a clip, and the turn of its head told from them.
pub struct Steady {
    solid: Solid,
    smoother: Smoother,
}

impl Faces {
    pub fn new(models: &Path, sure: f32) -> Result<Faces> {
        let b = bundle(models, "face_landmarker.task")?;
        let grid = Grid { cells: &[(8, 2), (16, 6)], range: (-1.0, 1.0), same: 0.5 };
        let mut shapes = Cpu::new(false);
        shapes.load(b.network("face_blendshapes.tflite")?)?;
        Ok(Faces {
            finder: Finder::new(&b, "face_detector.tflite", grid)?,
            looker: Looker::new(&b, "face_landmarks_detector.tflite", (0.0, 1.0), &[0, 1])?,
            shapes,
            sure,
            next: None,
        })
    }

    /// The face in the next picture of a clip, looked for where it was in the last one.
    pub fn follow(&mut self, pic: &Picture) -> Result<Option<Found>> {
        let from = match self.next.take() {
            Some(r) => Some(r),
            // The box turned so that the eyes are level.
            None => self.finder.find(pic, self.sure)?.first().map(|f| {
                Rect { turn: turn_of(f.keys[0], f.keys[1], pic, 0.0), ..f.rect() }.grown(pic, 1.5, 0.0)
            }),
        };
        let Some(r) = from else { return Ok(None) };
        let answer = self.looker.look(pic, r)?;
        if sigmoid(answer[1][0]) <= self.sure {
            return Ok(None);
        }
        let marks = self.place(&answer[0], r, pic);
        let turn = turn_of((marks[33].x, marks[33].y), (marks[263].x, marks[263].y), pic, 0.0);
        self.next = Some(Rect { turn, ..Rect::around(marks.iter().map(|m| (m.x, m.y))) }.grown(pic, 1.5, 0.0));

        let telling: Vec<f32> = TELLING
            .iter()
            .flat_map(|i| [marks[*i as usize].x * pic.w as f32, marks[*i as usize].y * pic.h as f32])
            .collect();
        let shapes = self.shapes.run(0, 0, &[&telling])?.remove(0);
        Ok(Some(Found { shapes: shapes[..].try_into().context("the expressions' network gives another number of them")?, marks }))
    }

    /// The network's points (pixels of its cut) in shares of the picture.
    fn place(&self, points: &[f32], r: Rect, pic: &Picture) -> Vec<Mark> {
        let side = self.looker.side as f32;
        let (pw, ph) = (pic.w as f32, pic.h as f32);
        let (w, h) = (r.w * pw, r.h * ph);
        let (sin, cos) = r.turn.sin_cos();
        let deep = (w * cos / pw).hypot(w * sin / ph);
        points
            .chunks_exact(3)
            .map(|p| {
                let (x, y) = ((p[0] / side - 0.5) * w, (p[1] / side - 0.5) * h);
                Mark { x: (x * cos - y * sin) / pw + r.x, y: (x * sin + y * cos) / ph + r.y, z: p[2] / side * deep, seen: 0.0 }
            })
            .collect()
    }
}

impl Steady {
    pub fn new(models: &Path) -> Result<Steady> {
        let b = bundle(models, "face_landmarker.task")?;
        let solid = Solid::read(b.file("geometry_pipeline_metadata_landmarks.binarypb")?)?;
        Ok(Steady { solid, smoother: Smoother::new(0.05, 80.0) })
    }

    /// What [`Faces::follow`] found in the next picture (`size`: the picture's), steadied by the ones before.
    pub fn next(&mut self, found: Option<Found>, size: [usize; 2], time_us: i64) -> Option<Face> {
        let Some(Found { mut marks, shapes }) = found else {
            self.smoother = Smoother::new(0.05, 80.0);
            return None;
        };
        self.smoother.smooth(&mut marks, size, time_us, None);
        Some(Face { shapes, head: self.solid.turn(&marks, size), marks })
    }
}

/// A solid head, to tell how the seen one is turned: the points of a plain face in cm, and how much each counts.
struct Solid {
    points: Vec<DVec3>,
    weights: Vec<(usize, f64)>,
}

/// The fields of a Protocol Buffers message: number, and either its bytes or its value.
fn fields(b: &[u8]) -> Option<Vec<(u64, &[u8], u64)>> {
    let mut at = 0;
    let mut out = Vec::new();
    let number = |at: &mut usize| -> Option<u64> {
        let (mut v, mut by) = (0u64, 0);
        loop {
            let c = *b.get(*at)?;
            *at += 1;
            v |= ((c & 0x7f) as u64).checked_shl(by)?;
            by += 7;
            if c < 0x80 {
                return Some(v);
            }
        }
    };
    while at < b.len() {
        let key = number(&mut at)?;
        let (bytes, value) = match key & 7 {
            0 => (&b[..0], number(&mut at)?),
            1 => (b.get(at..at + 8)?, 0),
            2 => {
                let n = number(&mut at)? as usize;
                (b.get(at..at.checked_add(n)?)?, 0)
            }
            5 => (b.get(at..at + 4)?, 0),
            _ => return None,
        };
        at += bytes.len();
        out.push((key >> 3, bytes, value));
    }
    Some(out)
}

impl Solid {
    fn read(b: &[u8]) -> Result<Solid> {
        let bad = "the face's solid head is not readable";
        let reals = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c) as f64).collect::<Vec<_>>();
        let (mut values, mut weights) = (Vec::new(), Vec::new());
        for (field, bytes, _) in fields(b).context(bad)? {
            let inner = if field == 1 || field == 2 { fields(bytes).context(bad)? } else { continue };
            if field == 1 {
                values.extend(inner.iter().filter(|f| f.0 == 3).flat_map(|f| reals(f.1)));
            } else {
                let id = inner.iter().find(|f| f.0 == 1).map_or(0, |f| f.2 as usize);
                let weight = inner.iter().find(|f| f.0 == 2).and_then(|f| reals(f.1).first().copied()).context(bad)?;
                weights.push((id, weight));
            }
        }
        // A place and a texture's place per point.
        let points: Vec<DVec3> = values.chunks_exact(5).map(|v| DVec3::new(v[0], v[1], v[2])).collect();
        ensure!(!weights.is_empty() && weights.iter().all(|w| w.0 < points.len()), bad);
        Ok(Solid { points, weights })
    }

    /// How the solid head is turned, moved and scaled to lie on `at` best: a rotation with a scale, and a move.
    fn fit(&self, at: &[DVec3]) -> (DMat3, DVec3) {
        let total: f64 = self.weights.iter().map(|w| w.1).sum();
        let mean = |p: &[DVec3]| self.weights.iter().map(|(i, w)| p[*i] * *w).sum::<DVec3>() / total;
        let (from, to) = (mean(&self.points), mean(at));
        let mut m = DMat3::ZERO;
        let mut own = 0.0;
        for (i, w) in &self.weights {
            let (a, b) = (self.points[*i] - from, at[*i] - to);
            m += DMat3::from_cols(b * a.x, b * a.y, b * a.z) * *w;
            own += a.length_squared() * w;
        }
        let r = rotation(m);
        // The scale that brings the turned head's points nearest.
        let along: f64 = self.weights.iter().map(|(i, w)| (r * (self.points[*i] - from)).dot(at[*i] - to) * w).sum();
        let m = r * (along / own);
        (m, to - m * from)
    }

    /// The seen head's transform against the solid one, the picture taken by a camera that sees 63 degrees up and down.
    fn turn(&self, marks: &[Mark], [w, h]: [usize; 2]) -> [f32; 16] {
        let high = 2.0 * (63f64.to_radians() / 2.0).tan();
        let wide = high * w as f64 / h as f64;
        // On the plane 1 cm before the camera.
        let near: Vec<DVec3> = marks[..self.points.len()]
            .iter()
            .map(|m| DVec3::new((m.x as f64 - 0.5) * wide, (0.5 - m.y as f64) * high, m.z as f64 * wide))
            .collect();
        let depth = near.iter().map(|p| p.z).sum::<f64>() / near.len() as f64;
        let scale = |p: &[DVec3]| self.fit(p).0.x_axis.length();
        // Farther away by how much smaller the head looks than it is; twice, for the first guess leaves perspective out.
        let away = |by: f64| -> Vec<DVec3> {
            near.iter()
                .map(|p| {
                    let z = (p.z - depth + 1.0) / by;
                    DVec3::new(p.x * z, p.y * z, -z)
                })
                .collect()
        };
        let first = scale(&near.iter().map(|p| DVec3::new(p.x, p.y, -p.z)).collect::<Vec<_>>());
        let second = scale(&away(first));
        let (m, t) = self.fit(&away(first * second));
        let m = DMat4::from_cols(m.x_axis.extend(0.0), m.y_axis.extend(0.0), m.z_axis.extend(0.0), t.extend(1.0));
        m.transpose().to_cols_array().map(|v| v as f32)
    }
}

/// The rotation nearest to a matrix (of its singular vectors, the last ones chosen so that nothing is mirrored).
pub fn rotation(m: DMat3) -> DMat3 {
    // The right singular vectors: the axes of m' m, found by turning pairs of them until they are square to each other.
    let mut a = m;
    let mut v = DMat3::IDENTITY;
    for _ in 0..30 {
        let mut off = 0.0f64;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let (x, y) = (a.col(p), a.col(q));
            let (xx, yy, xy) = (x.length_squared(), y.length_squared(), x.dot(y));
            if xy.abs() <= 1e-300 {
                continue;
            }
            off = off.max(xy.abs() / (xx * yy).sqrt());
            let z = (yy - xx) / (2.0 * xy);
            let t = z.signum() / (z.abs() + (1.0 + z * z).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = c * t;
            for m in [&mut a, &mut v] {
                let (x, y) = (m.col(p), m.col(q));
                *m.col_mut(p) = x * c - y * s;
                *m.col_mut(q) = x * s + y * c;
            }
        }
        if off < 1e-15 {
            break;
        }
    }
    let mut order = [0, 1, 2];
    order.sort_by(|i, j| a.col(*j).length_squared().total_cmp(&a.col(*i).length_squared()));
    let [i, j, _] = order;
    let (u1, u2) = (a.col(i).normalize(), a.col(j).normalize());
    let (v1, v2) = (v.col(i), v.col(j));
    let u = DMat3::from_cols(u1, u2, u1.cross(u2));
    let v = DMat3::from_cols(v1, v2, v1.cross(v2));
    u * v.transpose()
}
