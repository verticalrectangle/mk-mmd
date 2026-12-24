//! A clip's track: what was found in each frame, kept as `<set>/track/<id>.npz`.
//!
//! Per frame: the body (33 points) and the hands (2 x 21) on the full frame; the face (478 points, 52 expressions, the
//! head's transform) on an enlarged square around the head, found with the body's network on 24 sampled frames (small or
//! downward-looking faces are found far better when they are enlarged); the camera's motion ([`super::camera`]); and how
//! much each frame differs from the last, to find cuts. What was not found is NaN. Places are shares of the frame.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use mk_base::npz::{Array, Data, read_npz, write_npz};

const SCHEMA: i64 = 2;
pub const FACE: usize = 478;
pub const SHAPES: usize = 52;
pub const HAND: usize = 21;
pub const BODY: usize = 33;

/// A track. The lists hold a frame after the other.
#[derive(Clone, Debug, Default)]
pub struct Track {
    pub fps: f64,
    /// The frame's size in pixels.
    pub w: f64,
    pub h: f64,
    pub n: usize,
    /// The square the face was looked for in: left, top, side in pixels.
    pub roi: Option<[usize; 3]>,
    /// (x, y, z) of each point.
    pub face: Vec<[f32; 3]>,
    pub shapes: Vec<f32>,
    /// The head's transform, rows first.
    pub head: Vec<[f32; 16]>,
    /// Two hands a frame, in no order.
    pub hands: Vec<[f32; 3]>,
    /// (x, y, z, how likely in sight) of each point.
    pub body: Vec<[f32; 4]>,
    /// How far the camera's motion has carried the frame's middle since the first, in pixels.
    pub cam: Vec<[f32; 2]>,
    /// The share of the background that moved with it.
    pub cam_inl: Vec<f32>,
    /// The mean change of a thumbnail's greys since the last frame.
    pub fdiff: Vec<f32>,
}

impl Track {
    /// Point `i` of the face in frame `f`.
    pub fn face_at(&self, f: usize, i: usize) -> [f64; 2] {
        let p = self.face[f * FACE + i];
        [p[0] as f64, p[1] as f64]
    }

    pub fn body_at(&self, f: usize, i: usize) -> [f64; 4] {
        self.body[f * BODY + i].map(f64::from)
    }

    /// Expression `i` through the clip.
    pub fn shape(&self, i: usize) -> Vec<f64> {
        self.shapes.iter().skip(i).step_by(SHAPES).map(|v| *v as f64).collect()
    }

    /// The points of hand `k` in frame `f`.
    pub fn hand_at(&self, f: usize, k: usize) -> &[[f32; 3]] {
        &self.hands[(f * 2 + k) * HAND..][..HAND]
    }

    pub fn read(path: &Path) -> Result<Track> {
        let z = read_npz(path)?;
        let bad = |k: &str| format!("{}: not a track ({k})", path.display());
        let get = |k: &str| z.get(k).with_context(|| bad(k));
        let one = |k: &str| -> Result<f64> { get(k)?.f64()?.first().copied().with_context(|| bad(k)) };
        let list = |k: &str| -> Result<Vec<f32>> { Ok(get(k)?.f64()?.iter().map(|v| *v as f32).collect()) };
        let n = one("n")? as usize;
        let roi = get("roi")?.f64()?;
        let t = Track {
            fps: one("fps")?,
            w: one("W")?,
            h: one("H")?,
            n,
            roi: (roi.len() == 3 && roi[2] >= 0.0).then(|| [roi[0] as usize, roi[1] as usize, roi[2] as usize]),
            face: list("face_lm")?.as_chunks().0.to_vec(),
            shapes: list("face_bs")?,
            head: list("face_mat")?.as_chunks().0.to_vec(),
            hands: list("hand_lm")?.as_chunks().0.to_vec(),
            body: list("pose_lm")?.as_chunks().0.to_vec(),
            cam: list("cam")?.as_chunks().0.to_vec(),
            cam_inl: list("cam_inl")?,
            fdiff: list("fdiff")?,
        };
        let sizes = [
            (t.face.len(), FACE),
            (t.shapes.len(), SHAPES),
            (t.head.len(), 1),
            (t.hands.len(), 2 * HAND),
            (t.body.len(), BODY),
            (t.cam.len(), 1),
            (t.cam_inl.len(), 1),
            (t.fdiff.len(), 1),
        ];
        ensure!(n > 0 && sizes.iter().all(|(have, each)| *have == n * each), bad("its lists do not have a place for every frame"));
        Ok(t)
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let n = self.n;
        let whole = |v: i64| Array::new(Vec::new(), vec![v]);
        let real = |v: f64| Array::new(Vec::new(), vec![v]);
        let list = |shape: &[usize], v: Vec<f32>| Array::new(shape, v);
        let roi = self.roi.map_or(vec![-1i64; 3], |r| r.iter().map(|v| *v as i64).collect());
        let all: BTreeMap<&str, Array> = [
            ("schema", whole(SCHEMA)),
            ("tracker", Array::new(Vec::new(), Data::Text(vec!["mk".into()]))),
            ("fps", real(self.fps)),
            ("W", whole(self.w as i64)),
            ("H", whole(self.h as i64)),
            ("n", whole(n as i64)),
            ("roi", Array::new([3], roi)),
            ("face_lm", list(&[n, FACE, 3], self.face.as_flattened().to_vec())),
            ("face_bs", list(&[n, SHAPES], self.shapes.clone())),
            ("face_mat", list(&[n, 4, 4], self.head.as_flattened().to_vec())),
            ("hand_lm", list(&[n, 2, HAND, 3], self.hands.as_flattened().to_vec())),
            ("pose_lm", list(&[n, BODY, 4], self.body.as_flattened().to_vec())),
            ("cam", list(&[n, 2], self.cam.as_flattened().to_vec())),
            ("cam_inl", list(&[n], self.cam_inl.clone())),
            ("fdiff", list(&[n], self.fdiff.clone())),
        ]
        .into();
        write_npz(path, all.iter().map(|(k, a)| (*k, a)), true)
    }
}
