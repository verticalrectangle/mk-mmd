//! Hands: 21 points each, two hands at most.

use std::f32::consts::PI;
use std::path::Path;

use anyhow::Result;

use super::{Finder, Grid, Looker, Mark, Picture, Rect, around, bundle, turn_of};

pub const POINTS: usize = 21;
pub type Hand = [Mark; POINTS];

/// The direction from the wrist to the middle finger's root in a found hand's box, in radians. MediaPipe says 90, and means
/// degrees: the box is 27 degrees askew. Kept, for the points it gives are the ones we compare with; the next picture's box
/// comes from the points and is upright.
const ASKEW: f32 = 90.0;

/// Hands looked for at once.
const MOST: usize = 2;

pub struct Hands {
    finder: Finder,
    looker: Looker,
    /// How sure a palm found and a hand looked at must be; and two boxes that share more than this are the same hand.
    sure: f32,
    /// Where the hands will be in the next picture.
    pub next: Vec<Rect>,
}

impl Hands {
    pub fn new(models: &Path, sure: f32) -> Result<Hands> {
        let b = bundle(models, "hand_landmarker.task")?;
        let grid = Grid { cells: &[(8, 2), (16, 6)], range: (0.0, 1.0), same: 0.3 };
        Ok(Hands {
            finder: Finder::new(&b, "hand_detector.tflite", grid)?,
            looker: Looker::new(&b, "hand_landmarks_detector.tflite", (0.0, 1.0), &[0, 1])?,
            sure,
            next: Vec::new(),
        })
    }

    /// The hands in the next picture of a clip, followed from the last one. A picture on its own: empty
    /// `next` first.
    pub fn follow(&mut self, pic: &Picture) -> Result<Vec<Hand>> {
        let mut boxes = std::mem::take(&mut self.next);
        if boxes.len() < MOST {
            for f in self.finder.find(pic, self.sure)?.into_iter().take(MOST) {
                let palm = Rect { turn: turn_of(f.keys[0], f.keys[2], pic, ASKEW), ..f.rect() };
                let hand = palm.grown(pic, 2.6, -0.5);
                if !boxes.iter().any(|b| b.overlap(&hand) > self.sure) {
                    boxes.push(hand);
                }
            }
            boxes.truncate(MOST);
        }
        let mut out: Vec<Hand> = Vec::new();
        for r in boxes {
            let answer = self.looker.look(pic, r)?;
            if answer[1][0] <= self.sure {
                continue;
            }
            let side = self.looker.side as f32;
            let (sin, cos) = r.turn.sin_cos();
            let hand: Hand = std::array::from_fn(|i| {
                let p = &answer[0][i * 3..][..3];
                let (x, y) = (p[0] / side - 0.5, p[1] / side - 0.5);
                Mark {
                    x: (cos * x - sin * y) * r.w + r.x,
                    y: (sin * x + cos * y) * r.h + r.y,
                    // The network's depth is 0.4 of the width's scale.
                    z: p[2] / side / 0.4 * r.w,
                    seen: 0.0,
                }
            });
            if !out.iter().any(|o| same_hand(o, &hand, pic)) {
                self.next.push(next_box(&hand, pic));
                out.push(hand);
            }
        }
        Ok(out)
    }
}

fn apart(a: &Mark, b: &Mark, pic: &Picture) -> f32 {
    ((a.x - b.x) * pic.w as f32).hypot((a.y - b.y) * pic.h as f32)
}

/// Whether two hands are one seen twice: half of their points close together, against the palm's size, and their boxes over
/// each other.
fn same_hand(a: &Hand, b: &Hand, pic: &Picture) -> bool {
    let palm = |h: &Hand| apart(&h[0], &h[5], pic).max(apart(&h[5], &h[17], pic)).max(apart(&h[17], &h[0], pic));
    let near = palm(a).max(palm(b)) * 0.2;
    let close = a.iter().zip(b).filter(|(a, b)| apart(a, b, pic) < near).count();
    let rect = |h: &Hand| Rect::around(h.iter().map(|m| (m.x, m.y)));
    close >= 10 && rect(a).overlap(&rect(b)) > 0.2
}

/// The box of the hand in the next picture: around the palm and the fingers' first joints, turned along the hand.
fn next_box(h: &Hand, pic: &Picture) -> Rect {
    const STEADY: [usize; 12] = [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18];
    let (pw, ph) = (pic.w as f32, pic.h as f32);
    let mid = |of: fn(&Mark) -> f32| ((of(&h[5]) + of(&h[13])) / 2.0 + of(&h[9])) / 2.0;
    let turn = turn_of((h[0].x, h[0].y), (mid(|m| m.x), mid(|m| m.y)), pic, PI / 2.0);
    let level = Rect::around(STEADY.iter().map(|&i| (h[i].x, h[i].y)));
    let (sin, cos) = around(-turn).sin_cos();
    let turned = Rect::around(STEADY.iter().map(|&i| {
        let (x, y) = ((h[i].x - level.x) * pw, (h[i].y - level.y) * ph);
        (x * cos - y * sin, x * sin + y * cos)
    }));
    let (sin, cos) = turn.sin_cos();
    Rect {
        x: (turned.x * cos - turned.y * sin) / pw + level.x,
        y: (turned.x * sin + turned.y * cos) / ph + level.y,
        w: turned.w / pw,
        h: turned.h / ph,
        turn,
    }
    .grown(pic, 2.0, -0.1)
}
