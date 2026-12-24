//! Pen tracks: the maths of a pen held in a solved grip while its nib follows a recorded path (docs/design.md: Grips).
//!
//! A track is the project's reference data (docs/design.md: Project file): `{"frames": [frames], "<channel>": [[x, y, z],
//! ...]}` in world metres, one position per frame, e.g. `tracks/nib.json` with the channel `target` = where the nib has to
//! be. The pose stage solves ONE grip for the pen on the hand (the finger rotations, `target_in_wrist` and the writing
//! orientation of the pen), then for every frame puts the pen frame on the track and the wrist where the grip says: `wrist =
//! pen_frame @ inv(target_in_wrist)`, the arm IK goal acting on the bone's tail. The pen object rides the wrist bone, so its
//! origin (the nib) lands on the track within the IK's accuracy.
//!
//! Frames are matrices whose columns are x, y, z and the origin. Within 1e-9 of the Python; the noise's draws grade A.

use crate::maths::along_points;
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use mk_base::rng::Rng;
use serde_json::{Map, Value, json};
use std::path::Path;

/// A pen's recorded path: frames (increasing) and where the nib is on each.
#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub frames: Vec<f64>,
    pub pos: Vec<DVec3>,
}

impl Track {
    /// The track in a file's `channel`. The frames must increase and every sample must be a point.
    pub fn load(path: &Path, channel: &str) -> Result<Track> {
        let at = path.display();
        let doc: Value = serde_json::from_slice(&mk_base::reads::read(path).map_err(|e| anyhow!("{at}: {e}"))?)
            .map_err(|e| anyhow!("{at}: {e}"))?;
        Track::of(&doc, channel).map_err(|e| anyhow!("{at}: {e}"))
    }

    fn of(doc: &Value, channel: &str) -> Result<Track> {
        let own = Map::new();
        let doc = doc.as_object().unwrap_or(&own);
        let (Some(frames), Some(vals)) = (doc.get("frames"), doc.get(channel)) else {
            bail!("needs `frames` and the channel {} (has {})", channel.repr(), sorted(doc.keys()));
        };
        let frames: Option<Vec<f64>> = frames.as_array().and_then(|f| f.iter().map(Value::as_f64).collect());
        let frames = frames.ok_or_else(|| anyhow!("`frames` must be numbers"))?;
        let one = || anyhow!("{} must be one finite [x, y, z] per frame", channel.repr());
        let vals = vals.as_array().ok_or_else(one)?;
        if vals.len() != frames.len() || frames.is_empty() {
            bail!("{} frames but {} values in {}", frames.len(), vals.len(), channel.repr());
        }
        if vals.iter().any(Value::is_null) {
            bail!("{} has gaps (null): a pen track needs a position on every frame", channel.repr());
        }
        let point = |v: &Value| match v.as_array()?.as_slice() {
            [x, y, z] => Some(DVec3::new(x.as_f64()?, y.as_f64()?, z.as_f64()?)).filter(|p| p.is_finite()),
            _ => None,
        };
        let pos = vals.iter().map(point).collect::<Option<Vec<_>>>().ok_or_else(one)?;
        if frames.windows(2).any(|w| w[1] <= w[0]) {
            bail!("frames must be strictly increasing");
        }
        Ok(Track { frames, pos })
    }

    /// Where the nib is on a frame: linear between the samples, held before the first and after the last.
    pub fn at(&self, frame: f64) -> DVec3 {
        along_points(&self.frames, &self.pos, frame)
    }
}

/// The point the writing posture is solved at: the track's mean x, y at paper height (`paper_z`, else the lowest z of the
/// track, where the nib touches).
pub fn writing_spot(pos: &[DVec3], paper_z: Option<f64>) -> DVec3 {
    let mean = |f: fn(&DVec3) -> f64| np::mean(&pos.iter().map(f).collect::<Vec<_>>());
    let low = || pos.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
    DVec3::new(mean(|p| p.x), mean(|p| p.y), paper_z.unwrap_or_else(low))
}

/// How a held pen wavers.
#[derive(Clone, Copy, Debug)]
pub struct Wobble {
    /// degrees
    pub deg: f64,
    /// frames the noise is smoothed over
    pub tau: f64,
    pub seed: u64,
}

/// Slow random tilt of the pen on each of `n` frames, degrees about the world X and Y axes: low-passed noise (critically
/// damped) times `deg`, deterministic per seed, already settled on the first frame (the filter runs 6 time constants ahead
/// of it). A hand never holds a pen perfectly still.
pub fn tilt_wobble(n: usize, w: Wobble) -> Vec<[f64; 2]> {
    if w.deg == 0.0 {
        return vec![[0.0; 2]; n];
    }
    let warm = (6.0 * w.tau) as usize;
    let mut x = Rng::new(w.seed).normals(0.0, 1.0, 2 * (n + warm));
    if w.tau > 0.0 {
        let a = 1.0 - (-1.0 / w.tau).exp();
        for _ in 0..2 {
            let mut y = [x[0], x[1]];
            for v in x.chunks_exact_mut(2) {
                for k in 0..2 {
                    y[k] += a * (v[k] - y[k]);
                    v[k] = y[k];
                }
            }
        }
    }
    x[2 * warm..].chunks_exact(2).map(|v| [v[0] * w.deg, v[1] * w.deg]).collect()
}

/// The pen's world rotation: the writing orientation `r0` tilted by a wobble (degrees about world X, then world Y, applied
/// after it).
pub fn pen_rotation(r0: DMat3, [x, y]: [f64; 2]) -> DMat3 {
    DMat3::from_rotation_x(x.to_radians()) * DMat3::from_rotation_y(y.to_radians()) * r0
}

/// The rotation of a quaternion (w, x, y, z).
pub fn quat_matrix(q: [f64; 4]) -> DMat3 {
    let n = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let [w, x, y, z] = q.map(|v| v / n);
    DMat3::from_cols(
        DVec3::new(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)),
        DVec3::new(2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w)),
        DVec3::new(2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)),
    )
}

/// The pen's frame: its origin the nib's place, its axes the pen's rotation.
pub fn pen_frame(at: DVec3, rot: DMat3) -> DMat4 {
    DMat4::from_mat3_translation(rot, at)
}

/// The arm IK goals that put the pen's grip frame on each of `frames`: the wrist head frame `G @ inv(target_in_wrist)` moved
/// along the bone by its length (the IK acts on the tail).
pub fn goals(frames: &[DMat4], target_in_wrist: DMat4, bone_length: f64) -> Vec<DMat4> {
    let back = target_in_wrist.inverse() * DMat4::from_translation(DVec3::Y * bone_length);
    frames.iter().map(|g| *g * back).collect()
}

fn point(v: &Value) -> Option<Vec<f64>> {
    v.as_array()?.iter().map(Value::as_f64).collect()
}

/// The solver's `posture` table for a hand with a track: the user's keys win; `nib` (the track's writing spot at `paper_z`),
/// `facing` (the character's horizontal heading) and `shoulder` (where it really is in the seated pose) are filled in when
/// missing. Numbers are rounded to `decimals` (4: 0.1 mm) so that a rebuild with the same pose hits the solver's cache.
pub fn posture(
    user: Option<&Map<String, Value>>,
    pos: &[DVec3],
    facing: Option<DVec3>,
    shoulder: Option<DVec3>,
    decimals: i32,
) -> Result<Map<String, Value>> {
    let mut p = user.cloned().unwrap_or_default();
    let missing = |p: &Map<String, Value>, k: &str| p.get(k).is_none_or(Value::is_null);
    let list = |v: DVec3| json!(v.to_array());
    let bad = |k: &str, v: &Value| anyhow!("posture.{k} = {}: numbers", v.repr());
    if missing(&p, "nib") {
        let nib = writing_spot(pos, p.get("paper_z").and_then(Value::as_f64));
        p.insert("nib".into(), list(nib));
    }
    if missing(&p, "paper_z") {
        // of one point or several
        let nib = &p["nib"];
        let zs: Option<Vec<f64>> = match point(nib) {
            Some(q) => Some(q.chunks(3).filter_map(|q| q.get(2).copied()).collect()),
            None => nib.as_array().and_then(|a| a.iter().map(|q| point(q)?.get(2).copied()).collect()),
        };
        let zs = zs.filter(|z| !z.is_empty()).ok_or_else(|| bad("nib", nib))?;
        p.insert("paper_z".into(), np::mean(&zs).into());
    }
    for (k, v) in [("facing", facing), ("shoulder", shoulder)] {
        if let Some(v) = v.filter(|_| missing(&p, k)) {
            p.insert(k.into(), list(v));
        }
    }
    fn rounded(v: &mut Value, decimals: i32) -> Option<()> {
        match v {
            Value::Array(a) => a.iter_mut().try_for_each(|v| rounded(v, decimals)),
            v => {
                *v = np::round(v.as_f64()?, decimals).into();
                Some(())
            }
        }
    }
    for k in ["nib", "shoulder", "facing", "pole"] {
        if let Some(v) = p.get_mut(k).filter(|v| !v.is_null()) {
            rounded(v, decimals).ok_or_else(|| anyhow!("posture.{k}: numbers"))?;
        }
    }
    let z = p["paper_z"].as_f64().ok_or_else(|| bad("paper_z", &p["paper_z"]))?;
    p.insert("paper_z".into(), np::py_round(z, decimals as usize).into());
    Ok(p)
}

/// The posture's `table` ({z, center [x, y], radius}) from a world rest plane: its centre point and radius (`None`: the
/// plane is unbounded, every point over it counts).
pub fn table_spec(center: DVec3, radius: Option<f64>, up: DVec3) -> Value {
    let r = |x: f64| np::py_round(x, 4);
    let mut out = json!({"z": r(center.dot(up)), "center": [r(center.x), r(center.y)]});
    if let Some(radius) = radius {
        out["radius"] = r(radius).into();
    }
    out
}
