//! A prop and a set as the stages after theirs see them: the root in the scene and the card.

use crate::{Named, Table};
use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec3};
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix4, Vector3};
use mk_build::path::Path;
use mk_build::wear::On;
use mk_scene::{ObjectId, Scene};
use serde_json::Value;
use std::sync::Arc;

/// A point of a card or a table, `[x, y, z]`.
pub fn vec3(v: &Value) -> Result<Vector3> {
    let l = v.as_array().filter(|l| l.len() == 3).ok_or_else(|| anyhow!("{}: expected [x, y, z]", v.repr()))?;
    let n = |i: usize| l[i].as_f64().ok_or_else(|| anyhow!("{}: expected [x, y, z]", v.repr()));
    Ok([n(0)?, n(1)?, n(2)?].into())
}

/// A `[[prop]]` or one of a `[[scatter]]`.
#[derive(Clone, Debug)]
pub struct Prop {
    pub name: String,
    pub root: ObjectId,
    /// The builder's card, the project's `card_extra` merged, with `bounds`, `size` and `layers` measured.
    pub card: Table,
    /// How it is worn, once the pose stage has put it on somebody (or hung its cable).
    pub worn: Option<Worn>,
}

impl Prop {
    pub fn new(name: impl Into<String>, root: ObjectId, card: Table) -> Self {
        Prop { name: name.into(), root, card, worn: None }
    }

    /// The card's use points of a kind (`look`, `grip`, `sit`, `surface`, ...).
    pub fn uses(&self, kind: &str) -> &[Value] {
        self.card.get("use").and_then(|u| u.get(kind)).and_then(Value::as_array).map_or(&[], Vec::as_slice)
    }

    /// The use point `name` of a kind; without a name the only one of the kind.
    pub fn use_point(&self, kind: &str, name: Option<&str>) -> Result<&Table> {
        let items = self.uses(kind);
        let names = || items.iter().filter_map(|i| i["name"].as_str()).collect::<Vec<_>>().repr();
        let found = match name {
            None if items.len() == 1 => items.first(),
            None => bail!("prop {} has {} {kind} points: name one ({})", self.name.repr(), items.len(), names()),
            Some(n) => items.iter().find(|i| i["name"] == n),
        };
        found
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow!("prop {} has no {kind} point {} ({})", self.name.repr(), name.unwrap_or("").repr(), names()))
    }

    /// A point of the prop's own frame in the world, where the scene stands.
    pub fn world(&self, sc: &mut Scene, p: Vector3) -> Result<Vector3> {
        Ok(sc.world(self.root)? * p)
    }

    /// A direction of the prop's own frame in the world, unit.
    pub fn world_dir(&self, sc: &mut Scene, d: Vector3) -> Result<Vector3> {
        Ok((sc.world(self.root)?.to_3x3() * d).normalized())
    }

    /// The card's colliders.
    pub fn colliders(&self) -> &[Value] {
        self.card.get("colliders").and_then(Value::as_array).map_or(&[], Vec::as_slice)
    }
}

/// How a prop is worn, or a held one's cable hung.
#[derive(Clone, Debug)]
pub struct Worn {
    /// Who wears it.
    pub cast: String,
    /// The card's `wear` entry (None for a held prop with a cable) and what the project writes over it.
    pub entry: Option<Table>,
    pub over: Option<Table>,
    /// The prop's frame in the armature's at rest.
    pub at: DMat4,
    /// The cable's table, when it has one.
    pub cable: Option<Table>,
    pub strap: Option<StrapBand>,
    /// The floor the cable lies on: the wearer's root may be keyed off it later.
    pub floor_z: Option<f64>,
}

/// A strap as built, for its solve.
#[derive(Clone, Debug)]
pub struct StrapBand {
    pub object: ObjectId,
    /// Its inner face's line and the way it faces, the armature's rest frame.
    pub path: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    /// What holds each point: the prop, her body, nothing.
    pub on: Vec<On>,
    /// The body's surface under each point it lies on.
    pub under: Vec<Option<DVec3>>,
    /// The bones that carry it, and each point's weight on each (points x bones).
    pub bones: Vec<String>,
    pub weights: Vec<f64>,
    /// Metres.
    pub width: f64,
    pub thick: f64,
    pub standoff: f64,
    pub slack: f64,
    pub sim: bool,
}

/// A `[[set]]`.
#[derive(Clone, Debug)]
pub struct Set {
    pub name: String,
    pub root: ObjectId,
    pub card: Table,
    paths: Named<Arc<Path>>,
}

impl Set {
    pub fn new(name: impl Into<String>, root: ObjectId, card: Table) -> Self {
        Set { name: name.into(), root, card, paths: Named::default() }
    }

    pub fn world(&self, sc: &mut Scene, p: Vector3) -> Result<Vector3> {
        Ok(sc.world(self.root)? * p)
    }

    /// The card's path entry `name`.
    pub fn path_card(&self, name: &str) -> Option<&Value> {
        self.card.get("paths")?.get(name)
    }

    /// A path of the card as a dense arc-length curve in the world: as dense as a set's builder makes its own mesh, so
    /// vehicles and targets follow the road exactly. Made once.
    pub fn path(&mut self, sc: &mut Scene, name: &str) -> Result<Arc<Path>> {
        if let Some(p) = self.paths.get(name) {
            return Ok(p.clone());
        }
        let points = self.path_card(name).and_then(|p| p["points"].as_array()).ok_or_else(|| {
            let have = self.card.get("paths").and_then(Value::as_object).into_iter().flat_map(|p| p.keys());
            anyhow!("set {} has no path {} ({})", self.name.repr(), name.repr(), mk_base::pyjson::sorted(have))
        })?;
        let w: Matrix4 = sc.world(self.root)?;
        let pts: Vec<DVec3> = points.iter().map(|p| Ok((w * vec3(p)?).into())).collect::<Result<_>>()?;
        let path = Arc::new(Path::new(&pts, samples_per_seg(&pts, 2.0), false)?);
        self.paths.insert(name, path.clone());
        Ok(path)
    }
}

/// Catmull-Rom samples per control segment so the longest one is sampled every `step` metres or closer: heading and
/// curvature step at every facet of a coarse line, and a steering wheel driven by it jitters.
pub fn samples_per_seg(points: &[DVec3], step: f64) -> usize {
    let longest = points.windows(2).map(|w| mk_base::exact::norm(&(w[1] - w[0]).to_array())).fold(0.0, f64::max);
    (longest / step).ceil().clamp(8.0, 300.0) as usize
}

/// A `[[vehicle]]`'s drive, a value a frame of the scene.
#[derive(Clone, Debug, Default)]
pub struct Vehicle {
    /// Arc length along the path (m) and speed (m/s).
    pub s: Vec<f64>,
    pub v: Vec<f64>,
    pub pos: Vec<DVec3>,
}

/// A prop the flight stage hung on its target: the wire stage draws its wires.
#[derive(Clone, Debug)]
pub struct Flown {
    /// The empty it turns about.
    pub pivot: ObjectId,
    /// The frame its path is written in (columns).
    pub frame: glam::DMat3,
    /// Its root where it was built.
    pub home: Matrix4,
}
