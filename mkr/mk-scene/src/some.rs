//! Some of a mesh object's evaluated vertices: what a reader of a hand or a limb needs, without the rest of the body.

use anyhow::{Context, Result, anyhow, ensure};
use mkr_rig::skin::{SceneSkin, Spec};
use rayon::prelude::*;

use crate::ids::ObjectId;
use crate::mesh::MeshData;
use crate::sample::Request;
use crate::scene::Scene;
use mkr_rig::scene::Kind;

/// The vertices `used` of a mesh, with what deforms them and no faces.
fn part(m: &MeshData, used: &[u32]) -> MeshData {
    let pick = |all: &[[f32; 3]]| used.iter().map(|&v| all[v as usize]).collect::<Vec<_>>();
    let mut out = MeshData {
        positions: pick(&m.positions),
        vertex_groups: m.vertex_groups.clone(),
        shape_keys: m.shape_keys.iter().map(|(n, p)| (n.clone(), pick(p))).collect(),
        ..MeshData::default()
    };
    if !m.deform_offsets.is_empty() {
        out.deform_offsets.push(0);
        for &v in used {
            let own = m.deform_offsets[v as usize] as usize..m.deform_offsets[v as usize + 1] as usize;
            out.deform_groups.extend_from_slice(&m.deform_groups[own.clone()]);
            out.deform_weights.extend_from_slice(&m.deform_weights[own]);
            out.deform_offsets.push(out.deform_groups.len() as u32);
        }
    }
    out
}

impl Scene {
    /// The evaluated places of the vertices `used` of a mesh object, in its own space, on each of `frames`: those of
    /// [`Request::mesh`], bit for bit.
    pub fn vertices_at(&mut self, ob: ObjectId, used: &[u32], frames: &[f64]) -> Result<Vec<Vec<[f32; 3]>>> {
        self.check(ob)?;
        let v = self.pin();
        let i = v.object(ob.slot).ok_or_else(|| anyhow!("an object its version does not hold"))?;
        let o = &v.doc.objects[i];
        let data = o.data.as_deref().filter(|_| o.kind == "MESH").ok_or_else(|| anyhow!("'{}' is not a mesh object", o.name))?;
        // Every modifier the evaluator knows but a point cache moves a vertex by its own weights alone.
        if used.is_empty() || o.modifiers.is_empty() || o.modifiers.iter().any(|m| m.kind != "ARMATURE") {
            let mut req = Request::new();
            req.mesh(ob);
            let got = self.read_at(&req, frames)?;
            return Ok(got.mesh(ob)?.iter().map(|p| used.iter().map(|&v| p[v as usize]).collect()).collect());
        }
        let at = || format!("the evaluated mesh of '{}'", o.name);
        let m = v.doc.index_of::<mkr_rig::scene::Mesh>(data).ok_or_else(|| anyhow!("no mesh '{data}'"))?;
        let rest = self.meshes.get(v.slots[Kind::Mesh as usize].of[m]).with_context(at)?;
        ensure!(used.iter().all(|&v| (v as usize) < rest.positions.len()), "{}: no such vertex", at());
        let mesh = part(&rest, used).to_rig(&o.name, data, &Default::default());
        let ev = v.ev()?;
        let spec = Spec::from_scene(&v.doc, &o.name).with_context(at)?;
        let skin = SceneSkin::with_spec(&v.doc, ev.layout(), &o.name, &mesh, &spec).with_context(at)?;
        frames.par_iter().with_min_len(8).map_init(
            || (ev.state(), ev.new_frame(), skin.skin.work(), skin.skin.evaluated_local()),
            |(st, fr, work, out), &f| {
                ev.eval_with(st, f, fr)?;
                skin.deform_frame(fr, work, out)?;
                Ok(out.positions.clone())
            },
        ).collect()
    }
}
