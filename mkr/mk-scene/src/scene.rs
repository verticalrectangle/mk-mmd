//! The scene: its datablocks, and making, naming, linking and removing them.

use std::collections::{HashMap, HashSet};
use std::ops::Index;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use mk_base::xf::{Euler, EulerOrder, Matrix4, Quaternion, aa_to_euler, euler_to_aa};
use mkr_rig::scene::{
    Action, Armature, Camera, Collection, Constraint, CurveData, FCurve, IdRef, Kind, LayerCollection, Light, Marker,
    Material, MaterialSlot, Mesh, Modifier, Object, Pose, PoseBone, Record, Refer, Scene as Doc, SceneInfo, ShapeKeys,
    Spline, SplinePoint, Val, World,
};
use serde_json::Value;

use crate::custom::Custom;
use crate::graph::{self, Graph, collection_of};
use crate::ids::{
    ArmatureId, CollectionId, CurveId, Data, WorldId, FCurveId, Id, MaterialId, MeshId, ObjectId,
    Slots, Stack, Unit, collection_kind, data_kind, id_type,
};
use crate::kept::Kept;
use crate::mesh::{MeshData, Meshes};
use crate::{defaults, stand};

/// The scene of a build.
pub struct Scene {
    pub(crate) doc: Doc,
    pub(crate) slots: [Arc<Slots>; Kind::COUNT],
    /// By kind and slot: when the record was last written ([`Scene::now`]'s count).
    pub(crate) written: [Vec<u64>; Kind::COUNT],
    /// By F-curve: when it was last written (its keys or its settings).
    pub(crate) curve_written: Vec<u64>,
    /// By place in the document's list of animation data.
    pub(crate) anim_written: Vec<u64>,
    pub(crate) scene_written: u64,
    /// Counts every change.
    pub(crate) now: u64,
    /// The last change of anything but keys.
    pub(crate) structure: u64,
    /// The last removal or rename.
    pub(crate) removed: u64,
    pub(crate) graph: Option<(u64, Arc<Graph>, graph::Basis)>,
    /// Per action (by slot): its curves by path, as many as were indexed.
    pub(crate) curves_of: HashMap<u32, (usize, HashMap<String, Vec<(i32, u32)>>)>,
    pub(crate) stand: stand::State,
    pub(crate) kept: Kept,
    pub(crate) meshes: Meshes,
    /// Per material (by slot): its lit record (settings and node graph, in the bake's form), and whether a stage
    /// made or changed it.
    pub(crate) lit: HashMap<u32, (Arc<Value>, bool)>,
    /// Node groups' captures by name (interface and graph).
    pub(crate) groups: HashMap<String, Arc<Value>>,
    /// Objects that may be selected, by slot (a walk deselects those outside it).
    pub(crate) selected: Vec<u32>,
    /// (Kind, slot) -> the part it came from (its kind and name) and its name there.
    pub(crate) origin: HashMap<(Kind, u32), (Arc<(String, String)>, String)>,
    /// The parts merged, in order.
    pub(crate) merged: Vec<crate::part::Merged>,
}

impl<T: Record> Index<Id<T>> for Scene {
    type Output = T;
    /// The record as it stands: for what no frame change writes ([`Scene::object`] for what one does).
    fn index(&self, id: Id<T>) -> &T {
        &T::list(&self.doc)[self.at(id)]
    }
}
impl Index<FCurveId> for Scene {
    type Output = FCurve;
    fn index(&self, id: FCurveId) -> &FCurve {
        &self.doc.fcurves[id.index()]
    }
}

/// An object's rotation channel of its mode.
pub(crate) fn rotation_path(mode: &str) -> &'static str {
    match mode {
        "QUATERNION" => "rotation_quaternion",
        "AXIS_ANGLE" => "rotation_axis_angle",
        _ => "rotation_euler",
    }
}

pub(crate) fn f32s<const N: usize>(v: [f32; N]) -> [f64; N] {
    v.map(|x| x as f64)
}
pub(crate) fn to_f32<const N: usize>(v: [f64; N]) -> [f32; N] {
    v.map(|x| x as f32)
}

/// A name cut to what Blender keeps (63 bytes).
fn clip(name: &str, n: usize) -> &str {
    let mut n = n.min(name.len());
    while !name.is_char_boundary(n) {
        n -= 1;
    }
    &name[..n]
}

/// The base of a name (`x` of `x.001`).
pub(crate) fn base(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((b, n)) if n.len() >= 3 && n.bytes().all(|c| c.is_ascii_digit()) => b,
        _ => name,
    }
}

/// The name a new thing asking for `name` gets where `taken` says which are: itself, else its base with the lowest
/// free `.NNN`.
pub(crate) fn unique(name: &str, taken: impl Fn(&str) -> bool) -> String {
    let name = clip(name, 63);
    if !taken(name) {
        return name.to_string();
    }
    let mut b = base(name);
    loop {
        let n = (1..).map(|i| format!(".{i:03}")).find(|s| !taken(&format!("{b}{s}"))).unwrap_or_default();
        if b.len() + n.len() <= 63 {
            return format!("{b}{n}");
        }
        b = clip(b, 63 - n.len());
        if !taken(b) {
            return b.to_string();
        }
    }
}

pub(crate) fn id_ref(kind: Kind, name: &str) -> Val {
    Val::from(IdRef { id_type: id_type(kind).into(), name: name.into(), library: None })
}

impl Scene {
    pub(crate) fn from_doc(doc: Doc) -> Scene {
        let counts = [
            doc.objects.len(), doc.armatures.len(), doc.meshes.len(), doc.shape_keys.len(), doc.curves.len(),
            doc.cameras.len(), doc.lights.len(), doc.actions.len(), doc.collections.len(), doc.worlds.len(),
            doc.materials.len(),
        ];
        Scene {
            slots: counts.map(|n| Arc::new(Slots::new(n))),
            written: counts.map(|n| vec![0; n]),
            curve_written: vec![0; doc.fcurves.len()],
            anim_written: vec![0; doc.anim.len()],
            scene_written: 0,
            now: 0,
            structure: 0,
            removed: 0,
            graph: None,
            curves_of: HashMap::new(),
            stand: stand::State::new(&doc),
            kept: Kept::default(),
            meshes: Meshes::default(),
            lit: HashMap::new(),
            groups: HashMap::new(),
            selected: (0..doc.objects.len() as u32).collect(),
            origin: HashMap::new(),
            merged: Vec::new(),
            doc,
        }
    }

    /// The empty scene a build starts from.
    pub fn start() -> Scene {
        let doc = Doc::from_json("", defaults::START.as_bytes(), Default::default()).unwrap_or_else(|e| panic!("data/start.json: {e:#}"));
        Scene::from_doc(doc)
    }

    // ------------------------------------------------------------------------------------------- finding datablocks
    pub(crate) fn at<T: Record>(&self, id: Id<T>) -> usize {
        self.slots[T::KIND as usize].index(id).unwrap_or_else(|| panic!("a removed {:?} is used ({id:?})", T::KIND))
    }
    pub(crate) fn id_at<T: Record>(&self, i: usize) -> Id<T> {
        self.slots[T::KIND as usize].id(i)
    }
    pub(crate) fn check<T: Record>(&self, id: Id<T>) -> Result<usize> {
        self.slots[T::KIND as usize].index(id).ok_or_else(|| anyhow!("a {:?} that was removed from the scene", T::KIND))
    }

    /// The datablock of this kind named `name`.
    pub fn find<T: Record>(&self, name: &str) -> Option<Id<T>> {
        self.doc.index_of::<T>(name).map(|i| self.id_at(i))
    }
    /// The datablock named `name`; an `Err` naming it when the scene has none.
    pub fn get<T: Record>(&self, name: &str) -> Result<Id<T>> {
        self.find(name).ok_or_else(|| {
            anyhow!("bpy_prop_collection[key]: key \"{name}\" not found (bpy.data.{})", collection_of(T::KIND))
        })
    }
    /// Whether it is still in the scene.
    pub fn has<T: Record>(&self, id: Id<T>) -> bool {
        self.slots[T::KIND as usize].index(id).is_some()
    }
    /// Every datablock of this kind in Blender's order: by name, ASCII letters folded.
    pub fn ids<T: Record>(&self) -> Vec<Id<T>> {
        let list = T::list(&self.doc);
        // The scene's own collection, the first, is not one of `bpy.data`'s.
        let mut v: Vec<usize> = ((T::KIND == Kind::Collection) as usize..list.len()).collect();
        v.sort_by_cached_key(|&i| list[i].name().to_ascii_lowercase());
        v.into_iter().map(|i| self.id_at(i)).collect()
    }
    /// Every datablock of this kind in the document's order: the order they were made in, for a scene started empty. Not
    /// the scene's own collection.
    pub fn made<T: Record>(&self) -> Vec<Id<T>> {
        ((T::KIND == Kind::Collection) as usize..T::list(&self.doc).len()).map(|i| self.id_at(i)).collect()
    }
    pub fn name<T: Record>(&self, id: Id<T>) -> &str {
        self[id].name()
    }
    /// The scene's own settings, markers, custom properties.
    pub fn info(&self) -> &SceneInfo {
        &self.doc.scene
    }
    /// The scene's settings to write to (the frame it stands on moves by [`Scene::goto`]).
    pub fn edit_info(&mut self) -> &mut SceneInfo {
        self.pay(Unit::SCENE);
        self.now += 1;
        self.scene_written = self.now;
        self.structure = self.now;
        &mut self.doc.scene
    }
    pub fn frame_start(&self) -> i32 {
        self.doc.scene.frame_start
    }
    pub fn frame_end(&self) -> i32 {
        self.doc.scene.frame_end
    }
    pub fn frame_current(&self) -> i32 {
        self.doc.scene.frame_current
    }
    /// Frames a second.
    pub fn fps(&self) -> f64 {
        self.doc.scene.fps as f64 / self.doc.scene.fps_base
    }
    pub fn camera(&self) -> Option<ObjectId> {
        self.doc.scene.camera.as_deref().and_then(|n| self.find(n))
    }

    /// An object's data.
    pub fn data(&self, ob: ObjectId) -> Option<Data> {
        let o = &self[ob];
        let d = o.data.as_deref()?;
        Some(match data_kind(&o.kind)? {
            Kind::Mesh => Data::Mesh(self.find(d)?),
            Kind::Armature => Data::Armature(self.find(d)?),
            Kind::Curve => Data::Curve(self.find(d)?),
            Kind::Camera => Data::Camera(self.find(d)?),
            _ => Data::Light(self.find(d)?),
        })
    }
    /// The armature data of an armature object.
    pub fn armature_of(&self, ob: ObjectId) -> Result<ArmatureId> {
        match self.data(ob) {
            Some(Data::Armature(a)) => Ok(a),
            _ => bail!("'{}' is not an armature object", self[ob].name),
        }
    }
    pub fn mesh_of(&self, ob: ObjectId) -> Result<MeshId> {
        match self.data(ob) {
            Some(Data::Mesh(m)) => Ok(m),
            _ => bail!("'{}' is not a mesh object", self[ob].name),
        }
    }
    pub fn parent(&self, ob: ObjectId) -> Option<ObjectId> {
        self[ob].parent.as_deref().and_then(|p| self.find(p))
    }
    /// Its children, by name.
    pub fn children(&mut self, ob: ObjectId) -> Vec<ObjectId> {
        let g = self.graph();
        let mut v: Vec<ObjectId> =
            g.children[ob.slot as usize].iter().filter_map(|&s| self.slots[0].at(s)).map(|i| self.id_at(i)).collect();
        v.sort_by_cached_key(|&c| self[c].name.to_ascii_lowercase());
        v
    }
    /// The scene's objects in Blender's order: its collection's in link order, then each child collection's, depth
    /// first, each once.
    pub fn scene_objects(&self) -> Vec<ObjectId> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let mut todo: Vec<&str> = self.doc.collections.first().map(|c| c.name.as_str()).into_iter().collect();
        while let Some(n) = todo.pop() {
            let Some(i) = self.doc.index_of::<Collection>(n) else { continue };
            let c = &self.doc.collections[i];
            out.extend(c.objects.iter().filter(|o| seen.insert(o.as_str())).filter_map(|o| self.find::<Object>(o)));
            todo.extend(c.children.iter().rev().map(String::as_str));
        }
        out
    }

    pub(crate) fn graph(&mut self) -> Arc<Graph> {
        let objects = &self.slots[Kind::Object as usize];
        if let Some((at, g, basis)) = &mut self.graph {
            if *at != self.structure {
                *at = self.structure;
                if basis.follow(&self.doc, objects) {
                    *g = Arc::new(basis.graph());
                }
            }
            return g.clone();
        }
        let basis = graph::Basis::new(&self.doc, objects);
        let g = Arc::new(basis.graph());
        self.graph = Some((self.structure, g.clone(), basis));
        g
    }

    // ------------------------------------------------------------------------------------------------- reading, writing
    /// Selects an object, as an import leaves what it made: the next walk that leaves it out deselects it.
    pub fn select(&mut self, ob: ObjectId) {
        self.edit(ob).props.0.set("select", true);
        if !self.selected.contains(&ob.slot) {
            self.selected.push(ob.slot);
        }
    }
    pub(crate) fn touch(&mut self, kind: Kind, slot: u32) {
        self.now += 1;
        self.structure = self.now;
        self.written[kind as usize][slot as usize] = self.now;
    }

    /// The object with its stored values where the scene stands (its channels, custom properties, a bone's pose,
    /// matrices): what the frame changes owe it is written first.
    pub fn object(&mut self, id: ObjectId) -> &Object {
        self.pay(Unit::object(id.slot));
        &self[id]
    }
    /// Any datablock with its stored values where the scene stands.
    pub fn stored<T: Record>(&mut self, id: Id<T>) -> &T {
        self.pay(Unit { kind: Some(T::KIND), slot: id.slot });
        &self[id]
    }
    /// The record to write to. Not its name ([`Scene::rename`]), its `rotation_mode` where the rotation is to be
    /// kept ([`Scene::set_rotation_mode`]) or its collections ([`Scene::link`]). A constraint's or modifier's
    /// settings: [`Constraint`]'s fields, or `props` for one without a field.
    pub fn edit<T: Record>(&mut self, id: Id<T>) -> &mut T {
        let i = self.at(id);
        self.pay(Unit { kind: Some(T::KIND), slot: id.slot });
        self.touch(T::KIND, id.slot);
        self.doc.record_mut(i)
    }
    /// The object and one of its pose bones to write to.
    pub fn edit_bone(&mut self, ob: ObjectId, bone: &str) -> Result<&mut PoseBone> {
        let i = self.bone_index(ob, bone)?;
        Ok(&mut self.edit(ob).pose.as_mut().expect("a posed object").bones[i])
    }
    pub(crate) fn bone_index(&self, ob: ObjectId, bone: &str) -> Result<usize> {
        let o = &self[ob];
        let a = self.armature_of(ob)?;
        self[a].bones.iter().position(|b| b.name == bone).ok_or_else(|| anyhow!("armature '{}' has no bone '{bone}'", o.name))
    }
    pub fn edit_fcurve(&mut self, id: FCurveId) -> &mut FCurve {
        self.now += 1;
        self.structure = self.now;
        self.curve_written[id.index()] = self.now;
        let f = &mut self.doc.fcurves[id.index()];
        // A new record: what the evaluator derived from the old one is dropped with it.
        *f = Arc::new((**f).clone());
        Arc::get_mut(f).expect("a record just made")
    }

    /// The object's rotation as a quaternion, whatever its mode.
    pub fn rotation(&mut self, ob: ObjectId) -> Quaternion {
        let o = self.object(ob);
        match o.rotation_mode.as_str() {
            "QUATERNION" => Quaternion(to_f32(o.rotation_quaternion)).normalized(),
            "AXIS_ANGLE" => Quaternion::from_aa_channel(to_f32(o.rotation_axis_angle)),
            m => Euler::new(to_f32(o.rotation_euler), order(m)).to_quaternion(),
        }
    }

    /// Sets how an object is turned, its rotation kept in the new form as Blender converts it.
    pub fn set_rotation_mode(&mut self, ob: ObjectId, mode: &str) {
        let o = self.edit(ob);
        let (q, e, aa) = turned(&o.rotation_mode, mode, o.rotation_quaternion, o.rotation_euler, o.rotation_axis_angle);
        (o.rotation_quaternion, o.rotation_euler, o.rotation_axis_angle) = (q, e, aa);
        o.rotation_mode = mode.into();
    }
    /// The same for a pose bone.
    pub fn set_bone_rotation_mode(&mut self, ob: ObjectId, bone: &str, mode: &str) -> Result<()> {
        let b = self.edit_bone(ob, bone)?;
        let (q, e, aa) = turned(&b.rotation_mode, mode, b.rotation_quaternion, b.rotation_euler, b.rotation_axis_angle);
        (b.rotation_quaternion, b.rotation_euler, b.rotation_axis_angle) = (q, e, aa);
        b.rotation_mode = mode.into();
        Ok(())
    }

    /// Hangs an object from `parent` (or nothing); its channels and parent inverse stay as they are.
    pub fn set_parent(&mut self, ob: ObjectId, parent: Option<ObjectId>) -> Result<()> {
        let mut up = parent;
        while let Some(p) = up {
            ensure!(p != ob, "Object.parent: '{}' would be its own ancestor", self[parent.unwrap_or(ob)].name);
            up = self.parent(p);
        }
        let name = parent.map(|p| self[p].name.clone());
        self.edit(ob).parent = name;
        Ok(())
    }
    /// Hangs an object from a bone of the armature object `arm`.
    pub fn set_parent_bone(&mut self, ob: ObjectId, arm: ObjectId, bone: &str) -> Result<()> {
        self.bone_index(arm, bone)?;
        self.set_parent(ob, Some(arm))?;
        let o = self.edit(ob);
        o.parent_type = "BONE".into();
        o.parent_bone = bone.into();
        Ok(())
    }
    /// Gives an object other data of its kind.
    pub fn set_data(&mut self, ob: ObjectId, data: Data) -> Result<()> {
        let owner = self.owner(data);
        let k = collection_kind(&owner.collection);
        ensure!(k.is_some() && data_kind(&self[ob].kind) == k, "Object.data: a {} object does not take {data:?}", self[ob].kind);
        self.edit(ob).data = Some(owner.name);
        Ok(())
    }

    // ------------------------------------------------------------------------------------------ making datablocks
    /// Whether a name of this kind is taken.
    pub(crate) fn taken<T: Record>(&self, name: &str) -> bool {
        self.doc.index_of::<T>(name).is_some()
    }
    /// Records that keep their name among their properties too.
    fn mirror_name(&mut self, kind: Kind, i: usize, name: &str) {
        let props = match kind {
            Kind::Object => Some(&mut self.doc.record_mut::<Object>(i).props.0),
            Kind::Curve => Some(&mut self.doc.record_mut::<CurveData>(i).props.0),
            Kind::Camera => Some(&mut self.doc.record_mut::<Camera>(i).props.0),
            Kind::Light => Some(&mut self.doc.record_mut::<Light>(i).props.0),
            Kind::World => Some(&mut self.doc.record_mut::<World>(i).props.0),
            _ => None,
        };
        if let Some(p) = props.filter(|p| p.contains_key("name")) {
            p.insert("name", name.into());
        }
    }
    /// Adds `r` under Blender's unique name for the one it has.
    pub(crate) fn add<T: Record>(&mut self, mut r: T) -> Id<T> {
        r.set_name(unique(r.name(), |n| self.taken::<T>(n)));
        let i = self.doc.add_record(r).expect("a unique name");
        let name = T::list(&self.doc)[i].name().to_string();
        self.mirror_name(T::KIND, i, &name);
        let k = T::KIND as usize;
        let slot = Arc::make_mut(&mut self.slots[k]).push();
        self.written[k].push(0);
        self.touch(T::KIND, slot);
        if T::KIND == Kind::Object {
            self.selected.push(slot);
        }
        self.id_at(i)
    }

    fn unused(&self, data: Data) -> bool {
        let o = self.owner(data);
        let kind = collection_kind(&o.collection);
        !self.doc.objects.iter().any(|x| x.data.as_deref() == Some(&o.name) && data_kind(&x.kind) == kind)
    }

    /// A thing made again: the object of that name goes, its mesh or light with it when nothing else uses it, and a
    /// mesh of that name nothing uses.
    fn purge(&mut self, name: &str) -> Result<()> {
        if let Some(o) = self.find::<Object>(name) {
            let data = self.data(o);
            self.remove_object_only(o)?;
            match data {
                Some(d @ Data::Mesh(m)) if self.unused(d) => self.remove_data(m)?,
                Some(d @ Data::Light(l)) if self.unused(d) => self.remove_data(l)?,
                _ => {}
            }
        }
        if let Some(m) = self.find::<Mesh>(name)
            && self.unused(m.into())
        {
            self.remove_data(m)?;
        }
        Ok(())
    }

    /// An object of `data` (an empty without), linked into `collection` (`None`: the scene's), hanging from `parent`
    /// with an identity parent inverse, under Blender's unique name. Nothing of that name is removed.
    pub fn make_object(
        &mut self,
        name: &str,
        data: Option<Data>,
        collection: Option<CollectionId>,
        parent: Option<ObjectId>,
    ) -> Result<ObjectId> {
        let kind = match data {
            None => "EMPTY",
            Some(Data::Mesh(_)) => "MESH",
            Some(Data::Curve(_)) => "CURVE",
            Some(Data::Camera(_)) => "CAMERA",
            Some(Data::Light(_)) => "LIGHT",
            Some(Data::Armature(_)) => "ARMATURE",
            Some(d) => bail!("BlendData.objects.new(): {d:?} is not object data the model holds"),
        };
        let mut o: Object = defaults::record(&format!("object/{kind}"))?;
        o.name = name.into();
        o.data = data.map(|d| self.owner(d).name);
        o.parent = parent.map(|p| self[p].name.clone());
        o.collections.clear();
        o.in_scene = false;
        let materials = match data {
            Some(Data::Mesh(m)) => self[m].materials.clone(),
            Some(Data::Curve(c)) => self[c].materials.clone(),
            _ => Vec::new(),
        };
        o.material_slots = materials.into_iter().map(|material| MaterialSlot { link: "DATA".into(), material }).collect();
        active_material(&mut o);
        if let Some(Data::Armature(a)) = data {
            let mut pose: Pose = defaults::record("pose")?;
            let bone: PoseBone = defaults::record("pose_bone")?;
            pose.bones = self[a].bones.iter().map(|b| PoseBone { name: b.name.clone(), ..bone.clone() }).collect();
            o.pose = Some(pose);
        }
        let id = self.add(o);
        self.link(id, collection)?;
        Ok(id)
    }
    /// An empty of this name (a thing of the name is removed first).
    pub fn make_empty(&mut self, name: &str, collection: Option<CollectionId>, parent: Option<ObjectId>) -> Result<ObjectId> {
        self.purge(name)?;
        self.make_object(name, None, collection, parent)
    }
    /// A mesh datablock under Blender's unique name (nothing removed), handed to the bake as made here.
    pub fn make_mesh_data(&mut self, name: &str, mesh: MeshData, materials: &[Option<MaterialId>]) -> Result<MeshId> {
        let mut r: Mesh = defaults::record("mesh")?;
        r.name = name.into();
        r.vertices = mesh.positions.len();
        r.materials = materials.iter().map(|m| m.map(|m| self[m].name.clone())).collect();
        let id = self.add(r);
        self.meshes.made(id.slot, Arc::new(mesh));
        Ok(id)
    }
    /// A mesh object of this name (a thing of the name is removed first) with its own new mesh; `location` in metres,
    /// `rotation` in degrees (Euler XYZ).
    pub fn make_mesh(
        &mut self,
        name: &str,
        mesh: MeshData,
        materials: &[Option<MaterialId>],
        location: [f64; 3],
        rotation: [f64; 3],
        collection: Option<CollectionId>,
        parent: Option<ObjectId>,
    ) -> Result<ObjectId> {
        self.purge(name)?;
        let m = self.make_mesh_data(name, mesh, materials)?;
        let id = self.make_object(name, Some(m.into()), collection, parent)?;
        let o = self.edit(id);
        o.location = f32s(to_f32(location));
        o.rotation_euler = f32s(to_f32(rotation.map(f64::to_radians)));
        Ok(id)
    }
    /// A curve object of this name (a thing of the name is removed first) with `splines` `(POLY | NURBS, points
    /// [x, y, z, w])`; its settings are writes on its data after.
    pub fn make_curve(
        &mut self,
        name: &str,
        splines: &[(&str, &[[f64; 4]])],
        materials: &[Option<MaterialId>],
        collection: Option<CollectionId>,
        parent: Option<ObjectId>,
    ) -> Result<ObjectId> {
        self.purge(name)?;
        if let Some(c) = self.find::<CurveData>(name)
            && self.unused(c.into())
        {
            self.remove_data(c)?;
        }
        let mut r: CurveData = defaults::record("curve")?;
        r.name = name.into();
        r.materials = materials.iter().map(|m| m.map(|m| self[m].name.clone())).collect();
        r.splines = splines.iter().map(|(kind, points)| spline_of(kind, points, &r)).collect::<Result<_>>()?;
        let c = self.add(r);
        self.make_object(name, Some(c.into()), collection, parent)
    }
    /// Replaces a curve's splines by new ones, as [`Scene::make_curve`] makes them.
    pub fn set_splines(&mut self, c: CurveId, splines: &[(&str, &[[f64; 4]])]) -> Result<()> {
        let new = splines.iter().map(|(kind, points)| spline_of(kind, points, &self[c])).collect::<Result<_>>()?;
        self.edit(c).splines = new;
        Ok(())
    }
    pub fn make_camera(&mut self, name: &str, collection: Option<CollectionId>, parent: Option<ObjectId>) -> Result<ObjectId> {
        self.purge(name)?;
        let mut r: Camera = defaults::record("camera")?;
        r.name = name.into();
        let c = self.add(r);
        self.make_object(name, Some(c.into()), collection, parent)
    }
    /// `kind`: `POINT`, `SUN`, `SPOT` or `AREA`.
    pub fn make_light(&mut self, name: &str, kind: &str, collection: Option<CollectionId>, parent: Option<ObjectId>) -> Result<ObjectId> {
        self.purge(name)?;
        let mut r: Light = defaults::record(&format!("light/{kind}"))?;
        r.name = name.into();
        let l = self.add(r);
        self.make_object(name, Some(l.into()), collection, parent)
    }
    /// The collection of this name, made under `parent` (`None`: the scene's) when there is none.
    pub fn make_collection(&mut self, name: &str, parent: Option<CollectionId>) -> Result<CollectionId> {
        if let Some(c) = self.find::<Collection>(name) {
            return Ok(c);
        }
        let mut r: Collection = defaults::record("collection")?;
        r.name = name.into();
        let id = self.add(r);
        let name = self[id].name.clone();
        let under = parent.unwrap_or_else(|| self.master());
        self.edit(under).children.push(name.clone());
        self.layer_collection(&name, None);
        Ok(id)
    }
    /// A material of this name taken, or made (a node material); its lit record is set by [`Scene::set_lit`].
    pub fn make_material(&mut self, name: &str) -> Result<MaterialId> {
        let id = match self.find::<Material>(name) {
            Some(m) => m,
            None => self.new_material(name)?,
        };
        if !self[id].use_nodes {
            self.edit(id).use_nodes = true;
        }
        Ok(id)
    }
    /// A new material under Blender's unique name.
    pub fn new_material(&mut self, name: &str) -> Result<MaterialId> {
        let mut r: Material = defaults::record("material")?;
        r.name = name.into();
        Ok(self.add(r))
    }
    /// Adds a world under Blender's unique name and makes it the scene's.
    pub fn make_world(&mut self, w: World) -> WorldId {
        let id = self.add(w);
        let name = self[id].name.clone();
        self.edit_info().world = Some(name);
        id
    }
    /// Writes one of the scene's settings by its path under the scene (`eevee.use_raytracing`,
    /// `render.image_settings.quality`, `["mk_x"]`).
    pub fn set_setting(&mut self, path: &str, v: impl Into<Val>) -> Result<()> {
        let unknown = || anyhow!("the scene has no setting '{path}'");
        let v = v.into();
        let s = self.edit_info();
        if let Some(k) = path.strip_prefix("[\"").and_then(|p| p.strip_suffix("\"]")) {
            s.set_custom(k, v);
            return Ok(());
        }
        let (group, rest) = path.split_once('.').ok_or_else(unknown)?;
        let mut at = crate::path::settings(s, group).ok_or_else(unknown)?;
        let mut rest = rest;
        while let Some((k, r)) = rest.split_once('.') {
            let Some(Val::Map(m)) = at.get_mut(k) else { return Err(unknown()) };
            (at, rest) = (m, r);
        }
        ensure!(at.contains_key(rest), "the scene has no setting '{path}'");
        at.insert(rest, v);
        Ok(())
    }
    /// The material of this name taken or made and given a Principled BSDF of these: `color` and `emission` linear
    /// RGB, as the bake's lit record.
    pub fn make_principled(
        &mut self,
        name: &str,
        color: [f64; 3],
        rough: f64,
        metal: f64,
        emission: Option<([f64; 3], f64)>,
    ) -> Result<MaterialId> {
        let id = self.make_material(name)?;
        let mut rec: Value = match self.lit.get(&id.slot) {
            Some((r, _)) => (**r).clone(),
            None => serde_json::from_str(defaults::MATERIAL)?,
        };
        let f = |x: f64| x as f32 as f64;
        let rgba = |c: [f64; 3]| serde_json::json!([f(c[0]), f(c[1]), f(c[2]), 1.0]);
        let mut set = vec![("Base Color", rgba(color)), ("Roughness", f(rough).into()), ("Metallic", f(metal).into())];
        if let Some((c, s)) = emission {
            set.extend([("Emission Color", rgba(c)), ("Emission Strength", f(s).into())]);
        }
        let inputs = rec["tree"]["nodes"]
            .as_array_mut()
            .and_then(|n| n.iter_mut().find(|n| n["name"] == "Principled BSDF"))
            .and_then(|n| n["inputs"].as_array_mut())
            .ok_or_else(|| anyhow!("material '{name}': no 'Principled BSDF' node"))?;
        for i in inputs {
            if let Some((_, v)) = set.iter().find(|(n, _)| i["name"] == *n) {
                i["value"] = v.clone();
            }
        }
        self.set_lit(id, rec);
        Ok(id)
    }
    /// A material's lit record: its settings and node graph in the bake's form; `None` when nothing captured it.
    pub fn lit(&self, m: MaterialId) -> Option<&Arc<Value>> {
        self.lit.get(&m.slot).map(|x| &x.0)
    }
    pub fn set_lit(&mut self, m: MaterialId, record: Value) {
        self.lit.insert(m.slot, (Arc::new(record), true));
    }
    /// A node group's capture (its interface and graph), by name.
    pub fn node_group(&self, name: &str) -> Option<&Arc<Value>> {
        self.groups.get(name)
    }
    /// Adds a node group, or replaces the one of this name; what animates it is addressed by the answer.
    pub fn set_node_group(&mut self, name: &str, record: Value) -> Data {
        let known = self.doc.node_groups.iter().position(|n| n == name);
        let at = known.unwrap_or_else(|| {
            self.doc.node_groups.push(name.into());
            self.doc.node_groups.len() - 1
        });
        self.groups.insert(name.into(), Arc::new(record));
        Data::Group(at as u32)
    }
    /// A timeline marker (markers may share names); its index in `info().markers`.
    pub fn make_marker(&mut self, name: &str, frame: i32, camera: Option<ObjectId>) -> usize {
        let camera = camera.map(|c| self[c].name.clone());
        let m = &mut self.edit_info().markers;
        m.push(Marker { name: name.into(), frame, camera });
        m.len() - 1
    }

    /// Material slots of a mesh's or curve's data: `m` added, and a slot linked to it on every object using the data.
    pub fn add_material(&mut self, data: Data, m: Option<MaterialId>) -> Result<()> {
        let name = m.map(|m| self[m].name.clone());
        match data {
            Data::Mesh(d) => self.edit(d).materials.push(name.clone()),
            Data::Curve(d) => self.edit(d).materials.push(name.clone()),
            d => bail!("{d:?} has no materials"),
        }
        let owner = self.owner(data);
        let kind = collection_kind(&owner.collection);
        for i in 0..self.doc.objects.len() {
            let o = &self.doc.objects[i];
            if o.data.as_deref() == Some(&owner.name) && data_kind(&o.kind) == kind {
                let o = self.edit(self.id_at::<Object>(i));
                o.material_slots.push(MaterialSlot { link: "DATA".into(), material: name.clone() });
                active_material(o);
            }
        }
        Ok(())
    }

    pub(crate) fn master(&self) -> CollectionId {
        self.id_at(0)
    }
    pub(crate) fn layer_collection(&mut self, name: &str, lc: Option<&LayerCollection>) {
        let new = LayerCollection { exclude: false, hide_viewport: false, holdout: false, indirect_only: false };
        for v in &mut self.doc.view_layers {
            Arc::make_mut(v).layer_collections.entry(name.into()).or_insert_with(|| lc.cloned().unwrap_or(new.clone()));
        }
        self.now += 1;
        self.structure = self.now;
    }
    /// Puts an object in a collection (`None`: the scene's).
    pub fn link(&mut self, ob: ObjectId, collection: Option<CollectionId>) -> Result<()> {
        let c = collection.unwrap_or_else(|| self.master());
        let (cn, on) = (self[c].name.clone(), self[ob].name.clone());
        ensure!(!self[c].objects.contains(&on), "Error: Object '{on}' already in collection '{cn}'");
        self.edit(c).objects.push(on);
        self.edit(ob).collections.push(cn);
        Ok(())
    }
    pub fn unlink(&mut self, ob: ObjectId, c: CollectionId) -> Result<()> {
        let (cn, on) = (self[c].name.clone(), self[ob].name.clone());
        ensure!(self[c].objects.contains(&on), "Error: Object '{on}' not in collection '{cn}'");
        self.edit(c).objects.retain(|x| *x != on);
        self.edit(ob).collections.retain(|x| *x != cn);
        Ok(())
    }

    // -------------------------------------------------------------------------------------- constraints, modifiers
    pub(crate) fn stack<'s>(&'s self, s: Stack) -> Result<&'s [Constraint]> {
        Ok(match s {
            Stack::Object(o) => &self[o].constraints,
            Stack::Bone(o, b) => {
                let i = self.bone_index(o, b)?;
                &self[o].pose.as_ref().ok_or_else(|| anyhow!("'{}' has no pose", self[o].name))?.bones[i].constraints
            }
        })
    }
    fn edit_stack(&mut self, s: Stack) -> Result<&mut Vec<Constraint>> {
        Ok(match s {
            Stack::Object(o) => &mut self.edit(o).constraints,
            Stack::Bone(o, b) => &mut self.edit_bone(o, b)?.constraints,
        })
    }
    /// The constraint named `name` of a stack.
    pub fn constraint<'s, 'a>(&'s self, s: impl Into<Stack<'a>>, name: &str) -> Result<Option<&'s Constraint>> {
        Ok(self.stack(s.into())?.iter().find(|c| c.name == name))
    }
    /// Adds a constraint of `kind` (`IK`, `COPY_ROTATION`...) at the end of a stack with Blender's defaults, set up by
    /// `with`; its name (Blender's for the kind, made unique in the stack, unless `with` gives one).
    pub fn add_constraint<'a>(&mut self, s: impl Into<Stack<'a>>, kind: &str, with: impl FnOnce(&mut Constraint)) -> Result<String> {
        let s = s.into();
        let place = if matches!(s, Stack::Object(_)) { "object" } else { "bone" };
        let mut c: Constraint = defaults::record(&format!("constraint/{place}/{kind}"))?;
        with(&mut c);
        self.finish_constraint(s, &mut c);
        let stack = self.edit_stack(s)?;
        c.name = unique(&c.name, |n| stack.iter().any(|x| x.name == n));
        let name = c.name.clone();
        for x in stack.iter_mut().filter(|x| x.props.0.contains_key("active")) {
            x.props.0.set("active", false);
        }
        stack.push(c);
        Ok(name)
    }
    /// Changes a constraint; when `with` aims it elsewhere, whether it is valid is decided again as Blender does.
    pub fn edit_constraint<'a>(&mut self, s: impl Into<Stack<'a>>, name: &str, with: impl FnOnce(&mut Constraint)) -> Result<()> {
        let s = s.into();
        let i = self.stack(s)?.iter().position(|c| c.name == name).ok_or_else(|| anyhow!("no constraint '{name}'"))?;
        let mut c = self.stack(s)?[i].clone();
        with(&mut c);
        if self.stack(s)?[i] != c {
            self.finish_constraint(s, &mut c);
            self.edit_stack(s)?[i] = c;
        }
        Ok(())
    }
    pub fn remove_constraint<'a>(&mut self, s: impl Into<Stack<'a>>, name: &str) -> Result<()> {
        let s = s.into();
        let i = self.stack(s)?.iter().position(|c| c.name == name).ok_or_else(|| anyhow!("no constraint '{name}'"))?;
        self.edit_stack(s)?.remove(i);
        Ok(())
    }
    /// Whether what a constraint aims at can be aimed at.
    fn finish_constraint(&self, s: Stack, c: &mut Constraint) {
        const AIMED: [&str; 13] = [
            "COPY_LOCATION", "COPY_ROTATION", "COPY_SCALE", "COPY_TRANSFORMS", "LIMIT_DISTANCE", "TRANSFORM", "DAMPED_TRACK",
            "IK", "LOCKED_TRACK", "STRETCH_TO", "TRACK_TO", "CHILD_OF", "FLOOR",
        ];
        // Those that follow a curve: nothing else will do.
        const CURVED: [&str; 3] = ["FOLLOW_PATH", "CLAMP_TO", "SPLINE_IK"];
        mirror_constraint(c);
        if CURVED.contains(&c.kind.as_str()) && c.props.0.contains_key("is_valid") {
            let ok = c.target.as_deref().and_then(|t| self.find::<Object>(t)).is_some_and(|o| self[o].kind == "CURVE");
            c.props.0.set("is_valid", ok);
            return;
        }
        if !AIMED.contains(&c.kind.as_str()) || !c.props.0.contains_key("is_valid") {
            return;
        }
        let (own, bone) = match s {
            Stack::Object(o) => (o, None),
            Stack::Bone(o, b) => (o, Some(b)),
        };
        let own = self[own].name.as_str();
        let good = |target: Option<&str>, sub: &str, self_bone: bool| -> bool {
            let Some(t) = target else { return false };
            if bone.is_none() && t == own {
                return false;
            }
            let Some(ob) = self.find::<Object>(t).filter(|&o| self[o].kind == "ARMATURE") else {
                return self.find::<Object>(t).is_some();
            };
            if sub.is_empty() {
                return t != own;
            }
            self.bone_index(ob, sub).is_ok() && !(t == own && bone == Some(sub) && !self_bone)
        };
        let mut ok = good(c.target.as_deref(), &c.subtarget, c.kind == "IK");
        if ok && c.kind == "IK"
            && let Some(p) = c.props.0.get("pole_target").and_then(Val::as_id)
        {
            ok = good(Some(&p.name), c.props.0.get("pole_subtarget").and_then(Val::as_str).unwrap_or(""), false);
        }
        c.props.0.set("is_valid", ok);
    }
    /// Adds a modifier of `kind` at the end of an object's stack, set up by `with`; its name.
    pub fn add_modifier(&mut self, ob: ObjectId, name: &str, kind: &str, with: impl FnOnce(&mut Modifier)) -> Result<String> {
        let mut m: Modifier = defaults::record(&format!("modifier/{kind}"))?;
        let o = self.edit(ob);
        m.name = unique(name, |n| o.modifiers.iter().any(|x| x.name == n));
        with(&mut m);
        m.props.0.set("name", m.name.as_str());
        let name = m.name.clone();
        o.modifiers.push(m);
        Ok(name)
    }
    pub fn remove_modifier(&mut self, ob: ObjectId, name: &str) -> Result<()> {
        let i = self[ob].modifiers.iter().position(|m| m.name == name).ok_or_else(|| anyhow!("no modifier '{name}'"))?;
        self.edit(ob).modifiers.remove(i);
        if self[ob].kind == "CURVE" {
            self.stand.dropped.insert(ob.slot);
        }
        Ok(())
    }
    /// Sets a setting of a camera, light, curve, object, ... that has no field, held to its range as Blender does.
    /// `kind`: the record's (`camera`, `light/AREA`, `curve`, `object/MESH`).
    pub fn clamped(kind: &str, name: &str, v: impl Into<Val>) -> Val {
        defaults::clamp(kind, name, v.into())
    }

    // ---------------------------------------------------------------------------------------- renaming, removing
    /// Gives a datablock a name (Blender's unique one for `name`); every reference follows.
    pub fn rename<T: Record>(&mut self, id: Id<T>, name: &str) -> Result<()> {
        let i = self.check(id)?;
        let old = self[id].name().to_string();
        let new = unique(name, |n| n != old && self.taken::<T>(n));
        if new == old {
            return Ok(());
        }
        self.doc.rename_record::<T>(i, &new)?;
        self.mirror_name(T::KIND, i, &new);
        self.touch(T::KIND, id.slot);
        self.refer(T::KIND, &old, Refer::Name(new.clone()));
        let c = collection_of(T::KIND);
        for i in 0..self.doc.anim.len() {
            let o = &self.doc.anim[i].owner;
            if o.collection == c && o.name == old {
                let owner = mkr_rig::scene::Owner { name: new.clone(), ..o.clone() };
                self.doc.own_anim(i, owner);
                self.anim_written[i] = self.now;
            }
        }
        Ok(())
    }

    /// Every reference to `old` of `kind` becomes `to`.
    fn refer(&mut self, kind: Kind, old: &str, to: Refer) {
        let t = id_type(kind);
        let f = |k: &str, n: &str| if k == t && n == old { to.clone() } else { Refer::Keep };
        let r = |i: &IdRef| f(&i.id_type, &i.name);
        for i in 0..self.doc.objects.len() {
            if graph::object_refers(&self.doc.objects[i], &f) {
                let id = self.id_at::<Object>(i);
                graph::follow_object(self.edit(id), &f);
                if kind == Kind::Material {
                    active_material(self.doc.record_mut(i));
                }
            }
        }
        for i in 0..self.doc.anim.len() {
            if graph::anim_refers(&self.doc.anim[i], &f) {
                graph::follow_anim(self.edit_anim(i), &f);
            }
        }
        let name = |n: &mut Option<String>| {
            if n.as_deref() == Some(old) {
                *n = if let Refer::Name(n) = &to { Some(n.clone()) } else { None };
            }
        };
        match kind {
            Kind::Object | Kind::Collection => {
                for i in 0..self.doc.collections.len() {
                    let c = &self.doc.collections[i];
                    if (if kind == Kind::Object { &c.objects } else { &c.children }).iter().any(|x| x == old) {
                        let c = self.edit(self.id_at::<Collection>(i));
                        let l = if kind == Kind::Object { &mut c.objects } else { &mut c.children };
                        *l = std::mem::take(l).into_iter().filter_map(|x| graph::kept(x, t, &f)).collect();
                    }
                }
                if kind == Kind::Collection {
                    for v in &mut self.doc.view_layers {
                        let l = &mut Arc::make_mut(v).layer_collections;
                        if let Some(x) = l.remove(old)
                            && let Refer::Name(n) = &to
                        {
                            l.insert(n.clone(), x);
                        }
                    }
                } else {
                    let s = &self.doc.scene;
                    if s.camera.as_deref() == Some(old) || s.markers.iter().any(|m| m.camera.as_deref() == Some(old)) {
                        let s = self.edit_info();
                        name(&mut s.camera);
                        s.markers.iter_mut().for_each(|m| name(&mut m.camera));
                    }
                }
            }
            Kind::ShapeKeys | Kind::Material => {
                for i in 0..self.doc.meshes.len() {
                    let m = &self.doc.meshes[i];
                    if m.shape_keys.as_deref() == Some(old) || m.materials.iter().any(|x| x.as_deref() == Some(old)) {
                        let m = self.edit(self.id_at::<Mesh>(i));
                        if kind == Kind::ShapeKeys { name(&mut m.shape_keys) } else { m.materials.iter_mut().for_each(name) }
                    }
                }
                for i in 0..self.doc.curves.len() {
                    let m = &self.doc.curves[i];
                    if m.shape_keys.as_deref() == Some(old) || m.materials.iter().any(|x| x.as_deref() == Some(old)) {
                        let m = self.edit(self.id_at::<CurveData>(i));
                        if kind == Kind::ShapeKeys { name(&mut m.shape_keys) } else { m.materials.iter_mut().for_each(name) }
                    }
                }
            }
            Kind::World if self.doc.scene.world.as_deref() == Some(old) => name(&mut self.edit_info().world),
            _ => {}
        }
        for i in 0..self.doc.shape_keys.len() {
            if let Some(u) = &self.doc.shape_keys[i].user
                && let to @ (Refer::Name(_) | Refer::Clear) = r(u)
            {
                let k = self.edit(self.id_at::<ShapeKeys>(i));
                match (to, &mut k.user) {
                    (Refer::Name(n), Some(u)) => u.name = n,
                    _ => k.user = None,
                }
            }
        }
        macro_rules! bags {
            ($t:ty, $list:ident) => {
                for i in 0..self.doc.$list.len() {
                    if self.doc.$list[i].props.0.refers(&r) {
                        self.edit(self.id_at::<$t>(i)).props.0.refer(&r);
                    }
                }
            };
        }
        bags!(Camera, cameras);
        bags!(Light, lights);
        bags!(CurveData, curves);
        self.now += 1;
        self.structure = self.now;
        self.removed = self.now;
    }

    fn remove_data<T: Record>(&mut self, id: Id<T>) -> Result<()> {
        let i = self.check(id)?;
        let name = self[id].name().to_string();
        if data_kinds().contains(&T::KIND) {
            let users: Vec<&str> = self.doc.objects.iter().filter(|o| {
                o.data.as_deref() == Some(&name) && data_kind(&o.kind) == Some(T::KIND)
            }).map(|o| o.name.as_str()).take(5).collect();
            ensure!(users.is_empty(), "bpy.data.{}.remove('{name}'): still the data of {users:?}: remove those objects first", collection_of(T::KIND));
        }
        // What it leaves behind reads the frame changes as they were.
        self.pay_all();
        let c = collection_of(T::KIND);
        while let Some(a) = self.doc.anim.iter().position(|a| a.owner.collection == c && a.owner.name == name) {
            self.doc.remove_anim(a);
            self.anim_written.remove(a);
        }
        self.doc.remove_record::<T>(i);
        Arc::make_mut(&mut self.slots[T::KIND as usize]).remove(i);
        self.refer(T::KIND, &name, Refer::Clear);
        match T::KIND {
            Kind::Mesh => self.meshes.forget(id.slot),
            Kind::Material => {
                self.lit.remove(&id.slot);
            }
            Kind::Action => {
                self.curves_of.remove(&id.slot);
            }
            _ => {}
        }
        Ok(())
    }
    fn remove_object_only(&mut self, ob: ObjectId) -> Result<()> {
        self.remove_data(ob)
    }
    /// Deletes an object, and its data when nothing else uses it.
    pub fn remove_object(&mut self, ob: ObjectId) -> Result<()> {
        self.check(ob)?;
        let data = self.data(ob);
        self.remove_object_only(ob)?;
        match data {
            Some(d) if self.unused(d) => match d {
                Data::Mesh(x) => self.remove_data(x),
                Data::Curve(x) => self.remove_data(x),
                Data::Light(x) => self.remove_data(x),
                Data::Camera(x) => self.remove_data(x),
                Data::Armature(x) => self.remove_data(x),
                _ => Ok(()),
            },
            _ => Ok(()),
        }
    }
    /// Deletes a datablock other than an object ([`Scene::remove_object`]); object data only when no object uses it.
    pub fn remove<T: Record>(&mut self, id: Id<T>) -> Result<()> {
        ensure!(T::KIND != Kind::Object, "an object is removed by remove_object");
        self.remove_data(id)
    }

    /// Empties the scene: every object and collection, then what nothing uses of the meshes, armatures, cameras,
    /// lights, curves, actions and materials.
    pub fn clear(&mut self) -> Result<()> {
        self.pay_all();
        for o in self.ids::<Object>() {
            self.remove_object_only(o)?;
        }
        for c in self.ids::<Collection>() {
            self.remove(c)?;
        }
        for x in self.ids::<Mesh>() {
            self.remove(x)?;
        }
        for x in self.ids::<Armature>() {
            self.remove(x)?;
        }
        for x in self.ids::<Camera>() {
            self.remove(x)?;
        }
        for x in self.ids::<Light>() {
            self.remove(x)?;
        }
        for x in self.ids::<CurveData>() {
            self.remove(x)?;
        }
        let mut used = HashSet::new();
        for a in &self.doc.anim {
            used.extend(a.action.clone());
            for t in &a.nla_tracks {
                graph::each_strip(&t.strips, &mut |s| used.extend(s.action.clone()));
            }
        }
        for a in self.ids::<Action>() {
            if !used.contains(&self[a].name) {
                self.remove(a)?;
            }
        }
        for m in self.ids::<Material>() {
            self.remove(m)?;
        }
        Ok(())
    }
}

fn data_kinds() -> [Kind; 5] {
    [Kind::Mesh, Kind::Armature, Kind::Curve, Kind::Camera, Kind::Light]
}

pub(crate) fn order(mode: &str) -> EulerOrder {
    EulerOrder::from_blender(mode).unwrap_or(EulerOrder::Xyz)
}

type Turn = ([f64; 4], [f64; 3], [f64; 4]);
/// The three rotation channels after a change of mode, as Blender converts the one in use.
fn turned(old: &str, new: &str, q: [f64; 4], e: [f64; 3], aa: [f64; 4]) -> Turn {
    let special = |m: &str| m == "QUATERNION" || m == "AXIS_ANGLE";
    if old == new || !(special(old) || special(new)) {
        return (q, e, aa);
    }
    let quat = Quaternion(to_f32(q));
    let euler = || Euler::new(to_f32(e), order(old));
    // The quaternion left is made unit in place.
    let q = if old == "QUATERNION" { f32s(quat.normalized().0) } else { q };
    match new {
        "QUATERNION" if old == "AXIS_ANGLE" => (f32s(Quaternion::from_aa_channel(to_f32(aa)).0), e, aa),
        "QUATERNION" => (f32s(euler().to_quaternion().0), e, aa),
        "AXIS_ANGLE" if old == "QUATERNION" => (q, e, f32s(quat.normalized().to_aa_channel(false))),
        "AXIS_ANGLE" => (q, e, f32s(euler_to_aa(&euler()))),
        _ if old == "QUATERNION" => (q, f32s(quat.to_euler(order(new), None).angles), aa),
        _ => (q, f32s(aa_to_euler(to_f32(aa), order(new)).angles), aa),
    }
}

/// An object's `active_material` as Blender shows it: its active slot's material.
pub(crate) fn active_material(o: &mut Object) {
    if !o.props.0.contains_key("active_material") {
        return;
    }
    let i = o.props.0.get("active_material_index").and_then(Val::as_i64).unwrap_or(0);
    let m = usize::try_from(i).ok().and_then(|i| o.material_slots.get(i)?.material.as_deref());
    let v = m.map_or(Val::Null, |m| id_ref(Kind::Material, m));
    if o.props.0.get("active_material") != Some(&v) {
        o.props.0.insert("active_material", v);
    }
}

/// A new spline of `kind` through `points`, with its curve's resolutions.
fn spline_of(kind: &str, points: &[[f64; 4]], curve: &CurveData) -> Result<Spline> {
    let mut s: Spline = defaults::record(&format!("spline/{kind}"))?;
    let first = s.points.first().cloned().ok_or_else(|| anyhow!("a {kind} spline takes no points [x, y, z, w]"))?;
    s.points = points.iter().map(|&p| SplinePoint { co: f32s(to_f32(p)), ..first.clone() }).collect();
    if s.props.0.contains_key("point_count_u") {
        s.props.0.set("point_count_u", points.len() as i64);
    }
    for k in ["resolution_u", "resolution_v"] {
        if s.props.0.contains_key(k)
            && let Some(v) = curve.props.0.get(k)
        {
            s.props.0.insert(k, v.clone());
        }
    }
    Ok(s)
}

/// `key` of a bag that has it, when it differs.
fn put(b: &mut mkr_rig::scene::Bag, key: &str, v: Val) {
    if b.get(key).is_some_and(|x| *x != v) {
        b.insert(key, v);
    }
}

fn mirror_constraint(c: &mut Constraint) {
    let p = &mut c.props.0;
    put(p, "name", c.name.as_str().into());
    put(p, "mute", c.mute.into());
    put(p, "enabled", (!c.mute).into());
    put(p, "influence", c.influence.into());
    put(p, "subtarget", c.subtarget.as_str().into());
    put(p, "target", c.target.as_deref().map_or(Val::Null, |t| id_ref(Kind::Object, t)));
}

/// The bag's copies of an object's typed fields brought up to date (the file format holds both).
pub(crate) fn mirror(o: &mut Object) {
    let data = data_kind(&o.kind);
    let p = &mut o.props.0;
    if !p.is_empty() {
        put(p, "name", o.name.as_str().into());
        match (o.data.as_deref(), data) {
            (None, _) => put(p, "data", Val::Null),
            (Some(d), Some(k)) => put(p, "data", id_ref(k, d)),
            (Some(_), None) => {} // of a kind the scene does not hold (a light probe's): as it came
        }
        put(p, "parent", o.parent.as_deref().map_or(Val::Null, |n| id_ref(Kind::Object, n)));
        put(p, "parent_type", o.parent_type.as_str().into());
        put(p, "parent_bone", o.parent_bone.as_str().into());
        put(p, "parent_vertices", Val::List(o.parent_vertices.iter().map(|&v| v.into()).collect()));
        put(p, "rotation_mode", o.rotation_mode.as_str().into());
        put(p, "location", o.location.into());
        put(p, "rotation_euler", o.rotation_euler.into());
        put(p, "rotation_quaternion", o.rotation_quaternion.into());
        put(p, "rotation_axis_angle", o.rotation_axis_angle.into());
        put(p, "scale", o.scale.into());
        put(p, "delta_location", o.delta_location.into());
        put(p, "delta_rotation_euler", o.delta_rotation_euler.into());
        put(p, "delta_rotation_quaternion", o.delta_rotation_quaternion.into());
        put(p, "delta_scale", o.delta_scale.into());
        put(p, "matrix_parent_inverse", o.matrix_parent_inverse.into());
        put(p, "matrix_world", o.matrix_world.into());
        put(p, "hide_render", o.hide_render.into());
        put(p, "hide_viewport", o.hide_viewport.into());
    }
    o.constraints.iter_mut().for_each(mirror_constraint);
    for b in o.pose.iter_mut().flat_map(|p| &mut p.bones) {
        b.constraints.iter_mut().for_each(mirror_constraint);
    }
    for m in &mut o.modifiers {
        put(&mut m.props.0, "name", m.name.as_str().into());
    }
}

/// A 4x4 matrix of the records (row-major).
pub(crate) fn matrix(m: &[f64; 16]) -> Matrix4 {
    mk_base::xf::Matrix(std::array::from_fn(|i| std::array::from_fn(|j| m[4 * i + j] as f32)))
}
pub(crate) fn flat(m: &Matrix4) -> [f64; 16] {
    std::array::from_fn(|i| m.0[i / 4][i % 4] as f64)
}
