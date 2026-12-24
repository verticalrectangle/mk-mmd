//! Laying a ribbon out against the scene, from the scene's numbers (docs/design.md: Ribbons): the frame a path round a cast
//! member is laid out in ([`axes`]), the frames a ribbon shows on ([`frames`]), the pushing clear of the cast's bodies on
//! every frame it shows ([`keep_clear`]) and the gap that is left ([`least_gap`]), all of it in the frame of what the ribbon
//! rides.

use crate::ribbon::{self, Line, Push, Pushed, Ribbon, clock, value_at, visible};
use anyhow::Result;
use glam::{DMat3, DMat4, DVec3, Vec4Swizzles};
use mk_base::np;
use rayon::prelude::*;

/// The push measures every second frame; the report measures every frame.
const STRIDE: usize = 2;
/// Metres along the ribbon a push is smoothed over (a Gaussian's sigma): it bends round a body.
const BEND: f64 = 0.12;

/// The scene's clock.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub frame0: f64,
    pub fps: f64,
    pub start: i64,
    pub end: i64,
}

impl Clock {
    pub fn frame(&self, t: f64) -> f64 {
        self.frame0 + t * self.fps
    }

    pub fn time(&self, frame: i64) -> f64 {
        (frame as f64 - self.frame0) / self.fps
    }
}

/// The frame a path round a cast member is laid out in, from her root's unscaled turn: x her left, y her back, z up (the
/// root's turn about the vertical alone).
pub fn axes(root: DMat3) -> DMat3 {
    let y = root.y_axis - root.y_axis.z * DVec3::Z;
    let long = y.length();
    let y = if long > 1e-6 { y / long } else { DVec3::Y };
    DMat3::from_cols(y.cross(DVec3::Z), y, DVec3::Z)
}

/// The frames any of a ribbon shows on, inside the scene's range.
pub fn frames(r: &Ribbon, c: &Clock) -> std::ops::RangeInclusive<i64> {
    let from = c.frame(r.draw[0]).floor() as i64;
    let to = r.retract.or(r.chase).map_or(c.end, |s| c.frame(s[1]).ceil() as i64);
    from.max(c.start)..=to.min(c.end)
}

/// How far a sphere sinks into the nearest body (under 0: the gap; -inf where there is none), the unit way out of it, and
/// which body it is.
#[derive(Clone, Copy, Debug)]
pub struct Near {
    pub depth: f64,
    pub out: DVec3,
    pub body: Option<usize>,
}

/// The bodies a ribbon keeps clear of, and what it rides.
pub trait Bodies: Sync {
    /// For each sphere (middle in the world, radius) the body it is nearest to on a frame.
    fn near(&self, frame: i64, at: &[DVec3], radius: &[f64]) -> Vec<Near>;

    /// Where what the ribbon rides is on a frame, unscaled; the identity for nothing.
    fn ride(&self, frame: i64) -> DMat4;
}

/// The points of the line shown on a frame.
fn shown(r: &Ribbon, s: &[f64], t: f64) -> Vec<usize> {
    let (grow, tail) = clock(r, t);
    let length = s[s.len() - 1];
    (0..s.len()).filter(|i| visible(s[*i], length, grow, tail)).collect()
}

/// Moves the line's points clear of the bodies by `margin` on the frames it shows, `radius` holding its surface round each
/// point at its fattest; `rest` is where what it rides is on the frame it was laid out on. The line comes out spaced `ds`
/// apart again.
#[allow(clippy::too_many_arguments)]
pub fn keep_clear(
    r: &Ribbon,
    line: &mut Line,
    radius: &[f64],
    margin: f64,
    ds: f64,
    bodies: &impl Bodies,
    rest: DMat4,
    frames: &[i64],
    c: &Clock,
) -> Result<Pushed> {
    let stride = if frames.len() > 2 * STRIDE { STRIDE } else { 1 };
    let back = rest.inverse();
    let looks: Vec<(i64, Vec<usize>, Vec<f64>, DMat4)> = frames
        .iter()
        .step_by(stride)
        .map(|f| {
            let seen = shown(r, &line.s, c.time(*f));
            let fat = seen.iter().map(|i| radius[*i] + margin).collect();
            (*f, seen, fat, bodies.ride(*f) * back)
        })
        .filter(|look| !look.1.is_empty())
        .collect();
    let measure = |p: &[DVec3], need: &mut [f64], dir: &mut [DVec3]| {
        need.fill(f64::NEG_INFINITY);
        dir.fill(DVec3::ZERO);
        let found: Vec<Vec<Near>> = looks
            .par_iter()
            .map(|(f, seen, fat, m)| {
                let at: Vec<DVec3> = seen.iter().map(|i| m.transform_point3(p[*i])).collect();
                bodies.near(*f, &at, fat)
            })
            .collect();
        for ((_, seen, _, m), near) in looks.iter().zip(&found) {
            let home = DMat3::from_mat4(*m).transpose();
            for (i, n) in seen.iter().zip(near) {
                if n.depth > need[*i] {
                    need[*i] = n.depth;
                    dir[*i] = home * n.out;
                }
            }
        }
    };
    let gaps: Vec<f64> = line.s.windows(2).map(|w| w[1] - w[0]).collect();
    let sigma = f64::max(4.0, BEND / np::median(&gaps).max(1e-4));
    let how = Push { sigma, ..Push::default() };
    let pushed = ribbon::push_clear(&mut line.p, measure, line.pinned, how);
    (line.p, line.f, line.wscale, line.s) = ribbon::respace(&line.p, &line.f, &line.wscale, ds)?;
    Ok(pushed)
}

/// The least gap left between a ribbon and the bodies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gap {
    /// m; under 0: into the body
    pub gap: f64,
    pub frame: i64,
    pub body: Option<usize>,
}

/// The least gap between the ribbon as it shows, its pulses (`thick`, [`ribbon::pulse_keys`]) too, and the bodies over every
/// frame; none when no body is near on any.
#[allow(clippy::too_many_arguments)]
pub fn least_gap(
    r: &Ribbon,
    line: &Line,
    radius: &[f64],
    thick: &[(f64, f64)],
    bodies: &impl Bodies,
    rest: DMat4,
    frames: &[i64],
    c: &Clock,
) -> Option<Gap> {
    let back = rest.inverse();
    let worst: Vec<Option<Gap>> = frames
        .par_iter()
        .map(|&frame| {
            let t = c.time(frame);
            let seen = shown(r, &line.s, t);
            let m = bodies.ride(frame) * back;
            let fat = value_at(thick, t, 1.0);
            let at: Vec<DVec3> = seen.iter().map(|i| m.transform_point3(line.p[*i])).collect();
            let rad: Vec<f64> = seen.iter().map(|i| radius[*i] * fat).collect();
            let near = bodies.near(frame, &at, &rad);
            let deepest = near.iter().copied().reduce(|a, b| if b.depth > a.depth { b } else { a })?;
            Some(Gap { gap: -deepest.depth, frame, body: deepest.body })
        })
        .collect();
    worst.into_iter().flatten().filter(|g| g.gap < f64::INFINITY).reduce(|a, b| if b.gap < a.gap { b } else { a })
}

/// The line in the frame of what it rides, as the ribbon's object keeps it: its points and the way its flat side faces.
pub fn local(line: &Line, rest: DMat4) -> (Vec<DVec3>, Vec<DVec3>) {
    let back = rest.inverse();
    let turn = DMat3::from_cols(back.x_axis.xyz(), back.y_axis.xyz(), back.z_axis.xyz());
    (line.p.iter().map(|p| back.transform_point3(*p)).collect(), line.f.iter().map(|f| turn * *f).collect())
}
