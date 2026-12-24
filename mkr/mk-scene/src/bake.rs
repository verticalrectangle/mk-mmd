//! What the bake reads: the scene as it stands, held while it is read, and what stages made or changed of it.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use mkr_rig::eval::Evaluator;
use mkr_rig::meshcache::Mesh as RigMesh;
use mkr_rig::scene::{Generic, Kind, Scene as Doc};
use serde_json::Value;

use crate::ids::{LightId, MaterialId, ObjectId};
use crate::kept::Kept;
use crate::mesh::MeshData;
use crate::scene::Scene;
use crate::stand::Version;

/// The scene as it stood when it was asked for: writes to the scene do not reach it.
pub struct Standing {
    /// Its records, with the values of the frame it stood on (as a saved file has them).
    pub doc: Doc,
    version: Arc<Version>,
}

impl Standing {
    /// Its evaluator; its objects, F-curves and slots are numbered as in `doc`.
    pub fn evaluator(&self) -> Result<&Evaluator<'static>> {
        self.version.ev()
    }
}

impl Scene {
    /// The scene as it stands.
    pub fn standing(&mut self) -> Standing {
        let version = self.paid_version();
        Standing { doc: self.doc.clone(), version }
    }

    /// Whether a stage made or changed an object's mesh (its part's capture no longer draws it).
    pub fn mesh_handed(&self, ob: ObjectId) -> bool {
        self.mesh_of(ob).is_ok_and(|m| self.meshes.handed.contains(&m.slot))
    }
    /// Whether a stage made or changed a material's lit record.
    pub fn lit_handed(&self, m: MaterialId) -> bool {
        self.lit.get(&m.slot).is_some_and(|l| l.1)
    }

    /// A mesh object's rest mesh as a saved scene hands it over: its datablock's materials, and for one a stage made its
    /// normals as Blender stores custom ones.
    pub fn drawn_mesh(&self, ob: ObjectId) -> Result<Arc<MeshData>> {
        let id = self.mesh_of(ob)?;
        let rest = self.geometry(ob)?;
        if !self.meshes.handed.contains(&id.slot) {
            return Ok(rest);
        }
        let mut d = MeshData::clone(&rest);
        d.materials = self[id].materials.clone();
        d.settle_normals(self.meshes.made_here(id.slot).is_some());
        Ok(Arc::new(d))
    }

    /// Frees what only the stages before the bake read.
    pub fn free_stages(&mut self) {
        self.meshes.free_rigs();
        self.kept = Kept::default();
    }

    /// An object's rest mesh in the form the evaluator's skin, point caches and corner normals read; its points and
    /// triangles alone for an object nothing deforms. Kept until the mesh is given other data.
    pub fn rig_mesh(&self, ob: ObjectId) -> Result<Arc<RigMesh>> {
        let (o, id) = (&self[ob], self.mesh_of(ob)?);
        let still = o.modifiers.is_empty() && o.parent_type != "ARMATURE" && self[id].shape_keys.is_none();
        let kept = |k: &HashMap<(u32, bool), Arc<RigMesh>>| k.get(&(id.slot, still)).cloned();
        if let Some(m) = kept(&self.meshes.rest.lock().expect("no one stops halfway")) {
            return Ok(m);
        }
        let m = match self.meshes.folder(id.slot) {
            Some(dir) if still => RigMesh::read_form(dir)?,
            Some(dir) => RigMesh::read(dir)?,
            None if still => {
                let m = self.geometry(ob)?;
                RigMesh {
                    object: o.name.clone(),
                    name: self[id].name.clone(),
                    positions: m.positions.clone(),
                    corner_verts: m.corner_verts.clone(),
                    tri_corners: m.triangles.clone(),
                    ..RigMesh::default()
                }
            }
            None => self.drawn_mesh(ob).with_context(|| format!("the mesh of '{}'", o.name))?.to_rig(&o.name, &self[id].name, &self.meshes.key_forms),
        };
        let m = Arc::new(m);
        self.meshes.rest.lock().expect("no one stops halfway").insert((id.slot, still), m.clone());
        Ok(m)
    }

    /// A light's own settings as the bake records them.
    pub fn light_record(&self, l: LightId) -> Result<Value> {
        let l = &self[l];
        let of = match l.str("type")? {
            "POINT" => "PointLight",
            "SUN" => "SunLight",
            "SPOT" => "SpotLight",
            _ => "AreaLight",
        };
        crate::settings::light(&l.props.0, of)
    }

    /// Every node group's record, by name.
    pub fn node_groups(&self) -> impl Iterator<Item = (&str, &Value)> {
        self.groups.iter().map(|(n, g)| (n.as_str(), &**g))
    }

    /// Every material with a lit record, by name.
    pub fn lit_records(&self) -> impl Iterator<Item = (&str, &Arc<Value>)> {
        self.lit.iter().filter_map(|(&slot, l)| {
            let i = self.slots[Kind::Material as usize].at(slot)?;
            Some((self.doc.materials[i].name.as_str(), &l.0))
        })
    }
}
