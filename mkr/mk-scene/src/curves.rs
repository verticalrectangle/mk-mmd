//! Curve objects over frames: their control points and bevel depth on every frame in one walk, from which each frame's
//! mesh and box are made without the scene.

use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use mkr_rig::curvemesh::Tube;
use mkr_rig::scene::{Generic, Owner};
use rayon::prelude::*;

use crate::ids::ObjectId;
use crate::scene::Scene;
use crate::stand::Version;

/// A curve's control points (x, y, z, radius), its bevel depth and the share of its length that shows.
type Points = (Vec<[f64; 4]>, f64, f64);

/// A curve object on the frames it was read on.
pub struct Curve {
    name: String,
    tube: Tube,
    /// One a frame; frames that follow each other with the same points share them.
    at: Vec<Arc<Points>>,
}

/// Where a curve's numbers lie in an evaluated frame.
struct Place {
    curve: usize,
    slot: Option<usize>,
    depth: f64,
    end_slot: Option<usize>,
    end: f64,
}

impl Place {
    fn of(v: &Version, ob: ObjectId) -> Result<(Tube, Place)> {
        let i = v.object(ob.slot).ok_or_else(|| anyhow!("a curve its version does not hold"))?;
        let ob = &v.doc.objects[i];
        let cu = v.doc.curve(ob.data.as_deref().filter(|_| ob.kind == "CURVE").ok_or_else(|| anyhow!("'{}' is not a curve object", ob.name))?)?;
        let ev = v.ev()?;
        let curve = ev.layout().curves.iter().position(|&c| c == i).ok_or_else(|| anyhow!("'{}' is not a curve of the evaluator", ob.name))?;
        let owner = Owner { collection: "curves".into(), name: cu.name.clone(), embedded: None };
        let slot = ev.anim().slot(&owner, "bevel_depth", 0);
        let tube = Tube::new(cu)?;
        let end_slot = ev.anim().slot(&owner, "bevel_factor_end", 0);
        ensure!(end_slot.is_none() || tube.can_end().is_some(), "'{}': an animated bevel_factor_end on a cyclic spline", ob.name);
        Ok((tube, Place { curve, slot, depth: cu.f64("bevel_depth")?, end_slot, end: cu.f64("bevel_factor_end")? }))
    }
}

impl Curve {
    /// Its mesh on frame `f` of those it was read on: vertices in the object's space, triangles.
    pub fn mesh(&self, f: usize) -> Result<(Vec<[f32; 3]>, Vec<[u32; 3]>)> {
        let (points, depth, end) = &*self.at[f];
        let n = self.tube.max_vertices();
        let (mut p, mut nm, mut t) = (vec![[0f32; 3]; n], vec![[0f32; 3]; n], vec![[0u32; 3]; self.tube.max_triangles()]);
        let mut work = self.tube.work();
        work.set_end(*end);
        let shape = self.tube.eval(points, *depth, &mut work, &mut p, &mut nm, &mut t)
            .with_context(|| format!("'{}'", self.name))?;
        ensure!(shape.vertices > 0, "'{}': its mesh is empty", self.name);
        p.truncate(shape.vertices);
        t.truncate(shape.triangles);
        Ok((p, t))
    }

    /// Whether frame `f` has the same mesh as the frame before it.
    pub fn same(&self, f: usize) -> bool {
        f > 0 && Arc::ptr_eq(&self.at[f - 1], &self.at[f])
    }

    /// The box of its mesh on every frame, least corner and greatest, in the object's space.
    pub fn bounds(&self) -> Result<Vec<[[f32; 3]; 2]>> {
        let n = self.tube.max_vertices();
        let run = self.at.len().div_ceil(rayon::current_num_threads() * 4).max(1);
        let rows: Vec<Vec<[[f32; 3]; 2]>> = self.at.par_chunks(run).map(|at| -> Result<_> {
            let (mut work, mut p) = (self.tube.work(), vec![[0f32; 3]; n]);
            let mut out: Vec<[[f32; 3]; 2]> = Vec::with_capacity(at.len());
            for (j, c) in at.iter().enumerate() {
                if j > 0 && Arc::ptr_eq(&at[j - 1], c) {
                    out.push(out[j - 1]);
                    continue;
                }
                work.set_end(c.2);
                let k = self.tube.positions(&c.0, c.1, &mut work, &mut p).with_context(|| format!("'{}'", self.name))?;
                ensure!(k > 0, "'{}': its mesh is empty", self.name);
                let mut b = [[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]];
                for q in &p[..k] {
                    for a in 0..3 {
                        b[0][a] = b[0][a].min(q[a]);
                        b[1][a] = b[1][a].max(q[a]);
                    }
                }
                out.push(b);
            }
            Ok(out)
        }).collect::<Result<_>>()?;
        Ok(rows.concat())
    }
}

impl Scene {
    /// Curve objects on every frame of `frames`, in one walk of the scene that leaves it where it stands. A curve the
    /// bevel's maker refuses gives its reason.
    pub fn curves(&mut self, obs: &[ObjectId], frames: &[f64]) -> Result<Vec<std::result::Result<Curve, String>>> {
        for &o in obs {
            self.check(o)?;
        }
        let v = self.pin();
        let ev = v.ev()?;
        let made: Vec<Result<(Tube, Place)>> = obs.iter().map(|&o| Place::of(&v, o)).collect();
        let places: Vec<&Place> = made.iter().flatten().map(|m| &m.1).collect();
        let run = frames.len().div_ceil(rayon::current_num_threads() * 4).max(1);
        let rows: Vec<Vec<Vec<Arc<Points>>>> = if places.is_empty() {
            vec![]
        } else {
            frames.par_chunks(run).map(|fs| -> Result<_> {
                let (mut st, mut fr) = (ev.state(), ev.new_frame());
                let mut out: Vec<Vec<Arc<Points>>> = places.iter().map(|_| Vec::with_capacity(fs.len())).collect();
                for &f in fs {
                    ev.eval_with(&mut st, f, &mut fr)?;
                    for (p, out) in places.iter().zip(&mut out) {
                        let (points, depth) = (&fr.curves[p.curve], p.slot.map_or(p.depth, |s| fr.slots[s]));
                        let end = p.end_slot.map_or(p.end, |s| fr.slots[s]);
                        let last = out.last().filter(|l| l.1 == depth && l.2 == end && l.0 == *points).cloned();
                        out.push(last.unwrap_or_else(|| Arc::new((points.clone(), depth, end))));
                    }
                }
                Ok(out)
            }).collect::<Result<_>>()?
        };
        let mut k = 0;
        Ok(made.into_iter().zip(obs).map(|(m, &o)| {
            let (tube, _) = m.map_err(|e| format!("{e:#}"))?;
            let at = rows.iter().flat_map(|r| r[k].iter().cloned()).collect();
            k += 1;
            Ok(Curve { name: self[o].name.clone(), tube, at })
        }).collect())
    }
}
