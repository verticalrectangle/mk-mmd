//! Where the shapes a solve reads are on every frame, and which bones move them.

use anyhow::Result;
use mk_base::xf::Matrix4;
use mk_ctx::rig::rest;
use mk_scene::{Constraint, ObjectId, Request, Sample, Scene};
use mkr_solve::geom::{EYE, M3, Source, V3, mat_to_quat, mul, mul_v, add};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

/// A rotation (each column of unit length) and a place.
pub type Frame = (M3, V3);

/// A matrix's 3x3 part with each column divided by its length, and its translation.
pub fn unscaled(m: &Matrix4) -> Frame {
    let m = m.to_f64();
    unscaled_columns(std::array::from_fn(|i| m[i / 3][i % 3]), [m[0][3], m[1][3], m[2][3]])
}

fn unscaled_columns(mut r: M3, p: V3) -> Frame {
    for c in 0..3 {
        let n = (r[c] * r[c] + r[3 + c] * r[3 + c] + r[6 + c] * r[6 + c]).sqrt().max(1e-12);
        (0..3).for_each(|i| r[3 * i + c] /= n);
    }
    (r, p)
}

/// A frame given in another.
pub fn over(a: &Frame, b: &Frame) -> Frame {
    unscaled_columns(mul(&a.0, &b.0), add(mul_v(&a.0, b.1), a.1))
}

/// A bone at rest in its armature.
pub fn rest_frame(sc: &Scene, arm: ObjectId, bone: &str) -> Result<Frame> {
    Ok(unscaled(&rest(sc, arm, bone)?))
}

/// Adds what [`Track::read`] needs of `source` to a walk.
pub fn ask(sc: &Scene, source: &Source, req: &mut Request) -> Result<()> {
    match source.0.as_str() {
        "bone" => {
            let arm = sc.get(&source.1)?;
            req.world(arm).bones(arm, &[&source.2], true, false, false);
        }
        "object" => {
            req.world(sc.get(&source.2)?);
        }
        _ => {}
    }
    Ok(())
}

/// A source's frame on every frame of the build.
pub struct Track {
    pub pos: Vec<V3>,
    pub rot: Vec<M3>,
    /// Its turns, each on the side of the one before it.
    pub quat: Vec<[f64; 4]>,
}

impl Track {
    pub fn read(sc: &Scene, got: &Sample, source: &Source, frames: usize) -> Result<Track> {
        let of = |m: Vec<Frame>| {
            let mut quat: Vec<[f64; 4]> = m.iter().map(|f| mat_to_quat(&f.0)).collect();
            mk_ctx::keys::continuous(&mut quat);
            let (rot, pos) = m.into_iter().unzip();
            Track { pos, rot, quat }
        };
        Ok(match source.0.as_str() {
            "bone" => {
                let arm: ObjectId = sc.get(&source.1)?;
                let bones = got.bones(arm)?;
                let c = bones.index(&source.2)?;
                of(got.matrix_world(arm)?.iter().enumerate().map(|(f, w)| unscaled(&(*w * bones.frame(f)[c]))).collect())
            }
            "object" => of(got.matrix_world(sc.get(&source.2)?)?.iter().map(unscaled).collect()),
            _ => of(vec![(EYE, [0.0; 3]); frames]),
        })
    }
}

/// The tracks of these sources.
pub fn tracks(sc: &Scene, got: &Sample, sources: Vec<Source>, frames: usize) -> Result<HashMap<Source, Track>> {
    sources.into_par_iter().map(|s| Track::read(sc, got, &s, frames).map(|t| (s, t))).collect()
}

/// The tracks of `sources` as a solver takes them: rows of sources, frame by frame.
pub fn rows<T: Copy + Send + Sync>(tracks: &[&Track], frames: usize, of: impl Fn(&Track) -> &[T] + Sync) -> Vec<T> {
    let columns: Vec<&[T]> = tracks.iter().map(|t| of(t)).collect();
    (0..frames).flat_map(|f| columns.iter().map(move |c| c[f])).collect()
}

/// A bone: its armature's name and its own.
pub type Bone = (String, String);

/// Which bones move what, over a scene whose parents and constraints stay as they are.
pub struct Support<'s> {
    sc: &'s Scene,
    /// Armature -> bone -> its rest record's and its pose record's places.
    places: HashMap<String, HashMap<&'s str, (usize, Option<usize>)>>,
}

impl<'s> Support<'s> {
    pub fn new(sc: &'s Scene) -> Support<'s> {
        Support { sc, places: HashMap::new() }
    }

    fn arm(&self, name: &str) -> Option<ObjectId> {
        self.sc.find::<mk_scene::Object>(name).filter(|&a| self.sc[a].kind == "ARMATURE")
    }

    fn place(&mut self, b: &Bone) -> Option<(ObjectId, usize, Option<usize>)> {
        let arm = self.arm(&b.0)?;
        if !self.places.contains_key(&b.0) {
            let sc = self.sc;
            let pose = sc[arm].pose.as_ref().map_or(&[][..], |p| &p.bones);
            let posed: HashMap<&str, usize> = pose.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect();
            let bones = sc[sc.armature_of(arm).ok()?].bones.iter().enumerate();
            self.places.insert(b.0.clone(), bones.map(|(i, b)| (b.name.as_str(), (i, posed.get(b.name.as_str()).copied()))).collect());
        }
        let &(rest, pose) = self.places[&b.0].get(b.1.as_str())?;
        Some((arm, rest, pose))
    }

    /// The bones whose keys move what `sources` read: each bone read and its parents, the bone an object hangs from (through
    /// the object's parents) and the target bones of their constraints, followed through.
    pub fn of<'a>(&mut self, sources: impl IntoIterator<Item = &'a Source>) -> HashSet<Bone> {
        let sc = self.sc;
        let mut out = HashSet::new();
        let mut todo: Vec<Bone> = Vec::new();
        let targets = |all: &[Constraint], todo: &mut Vec<Bone>| {
            let aimed = all.iter().filter(|c| !c.subtarget.is_empty());
            todo.extend(aimed.filter_map(|c| Some((c.target.clone()?, c.subtarget.clone()))));
        };
        let mut seen: HashSet<ObjectId> = HashSet::new();
        for (kind, owner, name) in sources {
            if kind == "bone" {
                todo.push((owner.clone(), name.clone()));
            }
            let mut at: Option<ObjectId> = if kind == "object" { sc.find(name) } else { None };
            while let Some(o) = at.filter(|&o| seen.insert(o)) {
                let ob = &sc[o];
                if let (Some(p), "BONE") = (&ob.parent, ob.parent_type.as_str()) {
                    todo.push((p.clone(), ob.parent_bone.clone()));
                }
                targets(&ob.constraints, &mut todo);
                at = sc.parent(o);
            }
        }
        while let Some(b) = todo.pop() {
            if out.contains(&b) {
                continue;
            }
            let Some((arm, rest, pose)) = self.place(&b) else { continue };
            if let (Some(i), Some(p)) = (pose, &sc[arm].pose) {
                targets(&p.bones[i].constraints, &mut todo);
            }
            let data = sc.armature_of(arm).expect("an armature with bones");
            if let Some(p) = &sc[data].bones[rest].parent {
                todo.push((b.0.clone(), p.clone()));
            }
            out.insert(b);
        }
        out
    }
}
