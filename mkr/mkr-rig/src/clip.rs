//! The clip stage's depth search (docs/design.md: Shots: Clip ranges): on every frame a shot camera is keyed over, its
//! `clip_start` is half the depth of the nearest geometry inside its view (never under 1 mm; 1 m where it sees none),
//! the view widened by a tenth on each side; through a fisheye, half the distance of the nearest geometry whose
//! bounding sphere reaches into its cone of sight. A port of `mkmmd/core/clip.py` (the search, numpy) and of what
//! `mkmmd/blender/depth.py` and `mkmmd/blender/build/clip.py` do round it in Blender (the walk over the frames, the
//! keys, `Reach`), step for step: the same chunks of 256 triangles, the same order of refinement (objects by the
//! nearest corner of their boxes, then their chunks' boxes, then the chunks' triangles 2048 at a time, until no box
//! left can hold anything nearer), the same `near` from a depth.
//!
//! - [`View`], [`Cone`], [`near`], [`near_of`]: a perspective camera's widened pyramid of sight, a fisheye's cone.
//! - [`search`]: `tri_depth`, `box_depth`, `corner_bounds`, `chunks`, [`Piece`], `least_depth_of`; for a fisheye
//!   `sphere_bounds`, `tri_distance`, `least_distance_of` (`mkmmd.core.clip`'s functions of the same names, one item
//!   at a time where numpy takes arrays).
//! - [`lens`]: what the search needs of a fisheye (`mkmmd.core.fisheye`: `params`, `Lens.reach`).
//! - [`walk`]: the stage over the frames, in parallel, behind the [`Scene`] trait a caller implements: the depth each
//!   live camera finds on each frame, the keys `Clip.key` writes, the `Reach` records, the bake's `camera_clip` value
//!   of a frame.
//!
//! Where ours differs from the Python: not in the order of the arithmetic, which is numpy's as numpy 2.5 and its
//! OpenBLAS compute it on an x86-64 with FMA (`tests/clip_cases.py` measured it; every search result over the cases is
//! the Python's to the bit): a matrix product (`@`: a point's sides of the view, the vertices taken to the camera) is a
//! chain of fused multiply-adds along each row (`f64::mul_add`: a call, not an instruction, in a build without the
//! `fma` target feature), `einsum` sums its three products as `(p0 + p2) + p1`, a sum of three runs left to right, a
//! mean adds left to right and divides. Numpy on a machine without FMA rounds those products apart, and parts from
//! these by units in the last place. Two steps are not numpy's: the camera's place in a box's frame (LAPACK's inverse
//! there, glam's here), which only decides whether a camera within 1e-9 m of a solid box's side is inside it, and a
//! fisheye's reach (Python's own `math.hypot` there, glibc's here: the same over the cases), which only decides whether
//! a sphere grazing the cone's edge counts. Geometry is taken as finite (numpy's NaN propagation is not kept in the
//! chunks' boxes). In the walk ([`walk`]) the camera's matrix is normalized and inverted in 64 bits (Blender
//! normalizes it in 32 bits, a relative 6e-8 in its axes; numpy inverts it with LAPACK) and taken to each object with
//! glam's product: the depths are the Python's within 6e-13 relative over the cases. A deforming object's triangles are
//! chunked from its vertices on the first frame of each run of frames it is drawn with the same counts, where `Depth`
//! chunks them on the first frame the search reads them: the chunks only order and prune the work, so the depth is the
//! same unless rounding puts a triangle's computed depth under its chunk box's nearest corner.

pub mod lens;
pub mod search;
pub mod walk;

pub use lens::{Fields, Fisheye, Panorama, Projection};
pub use search::{Item, Mesh, Piece, Pieces, Scratch};
pub use walk::{Camera, Chunks, Drawn, Kind, Live, Reach, ReachBlock, Run, Scene, Seen, Shot};

use anyhow::{Result, bail};

/// The camera starts at this share of the depth of the nearest geometry it sees ...
pub const NEAR_SHARE: f64 = 0.5;
/// m: ... never nearer (geometry touching the lens).
pub const NEAR_MIN: f64 = 0.001;
/// m: where it sees no geometry at all.
pub const NEAR_NONE: f64 = 1.0;
/// The view is widened by this on each side.
pub const MARGIN: f64 = 1.1;
/// Triangles in a chunk of an object.
pub const CHUNK: usize = 256;
/// Triangles taken at a time.
pub const BATCH: usize = 2048;
/// m: a point this far outside a side of the view is on it.
pub const TOL: f64 = 1e-9;

/// Which side of the picture a camera's sensor spans (Blender's `sensor_fit`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Auto,
    Horizontal,
    Vertical,
}

impl Fit {
    pub fn from_blender(name: &str) -> Result<Fit> {
        Ok(match name {
            "AUTO" => Fit::Auto,
            "HORIZONTAL" => Fit::Horizontal,
            "VERTICAL" => Fit::Vertical,
            _ => bail!("clip: unknown sensor fit {name:?}"),
        })
    }
}

/// The pyramid of sight of a perspective camera, widened by `margin`: the tangents (x / depth, y / depth) of its left,
/// right, bottom and top sides. Points are in the camera's axes (x right, y up, looking down -z); its sides' inward
/// normals are (1, 0, xl), (-1, 0, -xr), (0, 1, yb), (0, -1, -yt) (n . p >= 0 inside), its edges the rays (x, y, -1)
/// for x in (xl, xr), y in (yb, yt), in that order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub xl: f64,
    pub xr: f64,
    pub yb: f64,
    pub yt: f64,
}

impl View {
    /// `lens` and `sensor` in mm (the sensor across the side `fit` names: the longer one with `Fit::Auto`), the
    /// picture `size` (w, h) in pixels, `shift` Blender's lens shift in shares of that side.
    pub fn new(lens: f64, sensor: f64, size: [f64; 2], shift: [f64; 2], fit: Fit, margin: f64) -> View {
        let [w, h] = size;
        let side = match fit {
            Fit::Auto => w.max(h),
            Fit::Horizontal => w,
            Fit::Vertical => h,
        };
        let k = sensor / lens / side;
        let (cx, cy) = (shift[0] * side, shift[1] * side);
        View {
            xl: (cx - margin * w / 2.0) * k,
            xr: (cx + margin * w / 2.0) * k,
            yb: (cy - margin * h / 2.0) * k,
            yt: (cy + margin * h / 2.0) * k,
        }
    }

    /// A point's place against the four sides (n . p, >= 0 inside each), as numpy's `p @ planes.T` gives it: a fused
    /// multiply-add along each row (a row's 0 and 1 drop out exactly).
    #[inline(always)]
    pub fn sides(&self, p: [f64; 3]) -> [f64; 4] {
        [p[2].mul_add(self.xl, p[0]), p[2].mul_add(-self.xr, -p[0]), p[2].mul_add(self.yb, p[1]), p[2].mul_add(-self.yt, -p[1])]
    }

    /// Its edges, from the camera along two sides each, with z = -1.
    pub fn rays(&self) -> [[f64; 3]; 4] {
        [[self.xl, self.yb, -1.0], [self.xl, self.yt, -1.0], [self.xr, self.yb, -1.0], [self.xr, self.yt, -1.0]]
    }
}

/// The sight of a fisheye camera: the rays within `half` radians of its axis (-z), widened by the margin (at most
/// every direction, pi).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cone {
    pub half: f64,
}

impl Cone {
    pub fn new(half: f64, margin: f64) -> Cone {
        let h = half * margin;
        Cone { half: if h < std::f64::consts::PI { h } else { std::f64::consts::PI } }
    }
}

/// The clip_start of a camera whose nearest visible geometry is `depth` m away (inf: it sees none).
pub fn near(depth: f64) -> f64 {
    if !depth.is_finite() {
        return NEAR_NONE;
    }
    let d = NEAR_SHARE * depth;
    if d > NEAR_MIN { d } else { NEAR_MIN }
}

/// The clip_start a least depth `depth` makes for a camera ending at `clip_end` (`depth.near_of`; None: the search
/// does not project the camera, its clip_start is left as it is).
pub fn near_of(depth: Option<f64>, clip_end: f64) -> Option<f64> {
    let n = near(depth?);
    let e = 0.5 * clip_end;
    Some(if e < n { e } else { n })
}

/// numpy's `minimum`: NaN when either is.
#[inline(always)]
pub(crate) fn nmin(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else if b <= a {
        b
    } else {
        f64::NAN
    }
}

/// numpy's `maximum`: NaN when either is.
#[inline(always)]
pub(crate) fn nmax(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else if b >= a {
        b
    } else {
        f64::NAN
    }
}
