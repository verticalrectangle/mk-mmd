//! A body: 33 points.

use std::path::Path;

use anyhow::Result;

use super::{Finder, Grid, Looker, Mark, Picture, Rect, Smoother, bundle, sigmoid};

pub const POINTS: usize = 33;

pub struct Pose {
    finder: Finder,
    looker: Looker,
    /// How sure a found body, and a body looked at, must be.
    sure: f32,
    /// Where the body will be in the next picture.
    pub next: Option<Rect>,
}

/// A body's points steadied over the pictures of a clip.
pub struct Steady {
    smoother: Smoother,
    seen: Option<[f32; POINTS]>,
}

impl Pose {
    pub fn new(models: &Path, sure: f32) -> Result<Pose> {
        let b = bundle(models, "pose_landmarker_full.task")?;
        let grid = Grid { cells: &[(8, 2), (16, 2), (32, 6)], range: (-1.0, 1.0), same: 0.5 };
        Ok(Pose {
            finder: Finder::new(&b, "pose_detector.tflite", grid)?,
            // Points, how sure, and a map per point of where it is.
            looker: Looker::new(&b, "pose_landmarks_detector.tflite", (0.0, 1.0), &[0, 1, 3])?,
            sure,
            next: None,
        })
    }

    /// The body in one picture, on its own.
    pub fn find(&mut self, pic: &Picture) -> Result<Option<[Mark; POINTS]>> {
        match self.seek(pic)? {
            Some(r) => Ok(self.look(pic, r)?.map(|l| l.0)),
            None => Ok(None),
        }
    }

    /// The body in the next picture of a clip, looked for where it was in the last one, and the size of its box in pixels.
    pub fn follow(&mut self, pic: &Picture) -> Result<Option<([Mark; POINTS], f32)>> {
        let from = match self.next.take() {
            Some(r) => Some(r),
            None => self.seek(pic)?,
        };
        let looked = match from {
            Some(r) => self.look(pic, r)?,
            None => None,
        };
        Ok(looked.map(|(marks, next)| {
            self.next = Some(next);
            (marks, (next.w * pic.w as f32 + next.h * pic.h as f32) / 2.0)
        }))
    }

    fn seek(&mut self, pic: &Picture) -> Result<Option<Rect>> {
        let found = self.finder.find(pic, self.sure)?;
        // From the hips' middle to a point that says how far the body reaches and which way is up.
        Ok(found.first().map(|f| Rect::from_axis(f.keys[0], f.keys[1], pic).grown(pic, 1.25, 0.0)))
    }

    /// The points in a box, and the box for the next picture.
    fn look(&mut self, pic: &Picture, r: Rect) -> Result<Option<([Mark; POINTS], Rect)>> {
        let answer = self.looker.look(pic, r)?;
        let [points, sure, maps] = &answer[..] else { anyhow::bail!("the body's network gives {} answers", answer.len()) };
        if sure[0] <= self.sure {
            return Ok(None);
        }
        let side = self.looker.side as f32;
        let (sin, cos) = r.turn.sin_cos();
        let mark = |i: usize| {
            let p = &points[i * 5..][..5];
            let (x, y) = sharpen(maps, points.len() / 5, i, p[0] / side, p[1] / side);
            let (x, y) = (x - 0.5, y - 0.5);
            Mark {
                x: (cos * x - sin * y) * r.w + r.x,
                y: (sin * x + cos * y) * r.h + r.y,
                z: p[2] / side * r.w,
                seen: sigmoid(p[3]),
            }
        };
        let (from, to) = (mark(POINTS), mark(POINTS + 1));
        let next = Rect::from_axis((from.x, from.y), (to.x, to.y), pic).grown(pic, 1.25, 0.0);
        Ok(Some((std::array::from_fn(mark), next)))
    }
}

impl Default for Steady {
    fn default() -> Steady {
        Steady { smoother: Smoother::new(0.05, 80.0), seen: None }
    }
}

impl Steady {
    /// What [`Pose::follow`] found in the next picture (`size`: the picture's), steadied by the ones before.
    pub fn next(&mut self, found: Option<([Mark; POINTS], f32)>, size: [usize; 2], time_us: i64) -> Option<[Mark; POINTS]> {
        let Some((mut marks, wide)) = found else {
            *self = Steady::default();
            return None;
        };
        let seen = self.seen.get_or_insert_with(|| marks.map(|m| m.seen));
        for (m, s) in marks.iter_mut().zip(seen) {
            *s = 0.1 * m.seen + 0.9 * *s;
            m.seen = *s;
        }
        self.smoother.smooth(&mut marks, size, time_us, Some(wide));
        Some(marks)
    }
}

/// A point's place made exact by its map: the middle of what the 7 by 7 cells around it say, when one of them is sure.
fn sharpen(maps: &[f32], count: usize, i: usize, x: f32, y: f32) -> (f32, f32) {
    let n = (maps.len() / count).isqrt();
    let (cx, cy) = ((x * n as f32) as i32, (y * n as f32) as i32);
    let inside = |v: i32| v >= 0 && v < n as i32;
    if !inside(cx) || !inside(cy) {
        return (x, y);
    }
    let (mut sum, mut top, mut wx, mut wy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for row in (cy - 3).max(0)..(cy + 4).min(n as i32) {
        for col in (cx - 3).max(0)..(cx + 4).min(n as i32) {
            let v = sigmoid(maps[(row as usize * n + col as usize) * count + i]);
            sum += v;
            top = top.max(v);
            wx += col as f32 * v;
            wy += row as f32 * v;
        }
    }
    if top >= 0.5 && sum > 0.0 { (wx / n as f32 / sum, wy / n as f32 / sum) } else { (x, y) }
}
