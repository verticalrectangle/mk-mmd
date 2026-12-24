//! Names for datablocks that stay good while the scene changes.

use std::marker::PhantomData;

use mkr_rig::scene::{
    Action, Armature, Camera, Collection, CurveData, Kind, Light, Material, Mesh, Object, ShapeKeys, World,
};

/// A datablock of the scene. Copied freely; stays the same through renames and other datablocks' removal. Used after
/// its own removal it panics (`sc[id]`) or is an `Err` (a verb).
pub struct Id<T> {
    pub(crate) slot: u32,
    pub(crate) generation: u32,
    of: PhantomData<fn() -> T>,
}

impl<T> Clone for Id<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Id<T> {}
impl<T> PartialEq for Id<T> {
    fn eq(&self, o: &Self) -> bool {
        (self.slot, self.generation) == (o.slot, o.generation)
    }
}
impl<T> Eq for Id<T> {}
impl<T> std::hash::Hash for Id<T> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (self.slot, self.generation).hash(h);
    }
}
impl<T> std::fmt::Debug for Id<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "#{}", self.slot)
    }
}

pub type ObjectId = Id<Object>;
pub type ArmatureId = Id<Armature>;
pub type MeshId = Id<Mesh>;
pub type KeysId = Id<ShapeKeys>;
pub type CurveId = Id<CurveData>;
pub type CameraId = Id<Camera>;
pub type LightId = Id<Light>;
pub type MaterialId = Id<Material>;
pub type ActionId = Id<Action>;
pub type CollectionId = Id<Collection>;
pub type WorldId = Id<World>;

/// An F-curve: its place in the scene's table, from which none is ever taken out while the scene lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FCurveId(pub(crate) u32);

impl FCurveId {
    /// Its index in the scene's F-curve table.
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Any datablock that can have animation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Data {
    Object(ObjectId),
    Armature(ArmatureId),
    Mesh(MeshId),
    /// A mesh's or curve's shape keys.
    Keys(KeysId),
    Curve(CurveId),
    Camera(CameraId),
    Light(LightId),
    Material(MaterialId),
    /// A material's node tree.
    NodeTree(MaterialId),
    /// A world's node tree.
    WorldTree(WorldId),
    World(WorldId),
    /// A node group: its place among the document's, to which groups are only ever added (`Scene::set_node_group`).
    Group(u32),
    Scene,
}

macro_rules! from_id {
    ($($t:ident $v:ident),*) => { $(impl From<$t> for Data { fn from(i: $t) -> Data { Data::$v(i) } })* };
}
from_id!(
    ObjectId Object, ArmatureId Armature, MeshId Mesh, KeysId Keys, CurveId Curve, CameraId Camera, LightId Light,
    MaterialId Material, WorldId World
);

/// A constraint stack: an object's or a pose bone's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stack<'a> {
    Object(ObjectId),
    Bone(ObjectId, &'a str),
}
impl From<ObjectId> for Stack<'_> {
    fn from(o: ObjectId) -> Self {
        Stack::Object(o)
    }
}
impl<'a> From<(ObjectId, &'a str)> for Stack<'a> {
    fn from((o, b): (ObjectId, &'a str)) -> Self {
        Stack::Bone(o, b)
    }
}

pub(crate) const NONE: u32 = u32::MAX;

/// One kind's slots over its record list.
#[derive(Debug, Clone, Default)]
pub(crate) struct Slots {
    /// Slot -> generation.
    pub generation: Vec<u32>,
    /// Slot -> index in the list, or `NONE`.
    pub at: Vec<u32>,
    /// Index in the list -> slot.
    pub of: Vec<u32>,
}

impl Slots {
    pub fn new(n: usize) -> Slots {
        let of: Vec<u32> = (0..n as u32).collect();
        Slots { generation: vec![0; n], at: of.clone(), of }
    }
    /// A slot for the record just appended. Slots are not used again: a frame change owed may still name one.
    pub fn push(&mut self) -> u32 {
        let slot = self.at.len() as u32;
        self.at.push(self.of.len() as u32);
        self.generation.push(0);
        self.of.push(slot);
        slot
    }
    pub fn remove(&mut self, i: usize) {
        let slot = self.of.remove(i) as usize;
        self.at[slot] = NONE;
        self.generation[slot] += 1;
        for &s in &self.of[i..] {
            self.at[s as usize] -= 1;
        }
    }
    pub fn id<T>(&self, i: usize) -> Id<T> {
        let slot = self.of[i];
        Id { slot, generation: self.generation[slot as usize], of: PhantomData }
    }
    pub fn index<T>(&self, id: Id<T>) -> Option<usize> {
        let s = id.slot as usize;
        (self.generation.get(s) == Some(&id.generation)).then(|| self.at[s]).filter(|&i| i != NONE).map(|i| i as usize)
    }
    /// The index of a slot still in use.
    pub fn at(&self, slot: u32) -> Option<usize> {
        self.at.get(slot as usize).copied().filter(|&i| i != NONE).map(|i| i as usize)
    }
}

/// A datablock a frame change writes: its kind and slot. The scene's is `(None, 0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Unit {
    pub kind: Option<Kind>,
    pub slot: u32,
}

impl Unit {
    pub fn object(slot: u32) -> Unit {
        Unit { kind: Some(Kind::Object), slot }
    }
    pub const SCENE: Unit = Unit { kind: None, slot: 0 };
}

/// The kind and `id_type` of a `bpy.data` collection's name.
pub(crate) fn collection_kind(c: &str) -> Option<Kind> {
    Some(match c {
        "objects" => Kind::Object,
        "armatures" => Kind::Armature,
        "meshes" => Kind::Mesh,
        "shape_keys" => Kind::ShapeKeys,
        "curves" => Kind::Curve,
        "cameras" => Kind::Camera,
        "lights" => Kind::Light,
        "actions" => Kind::Action,
        "collections" => Kind::Collection,
        "worlds" => Kind::World,
        "materials" => Kind::Material,
        _ => return None,
    })
}
pub(crate) fn id_type(k: Kind) -> &'static str {
    match k {
        Kind::Object => "OBJECT",
        Kind::Armature => "ARMATURE",
        Kind::Mesh => "MESH",
        Kind::ShapeKeys => "KEY",
        Kind::Curve => "CURVE",
        Kind::Camera => "CAMERA",
        Kind::Light => "LIGHT",
        Kind::Action => "ACTION",
        Kind::Collection => "COLLECTION",
        Kind::World => "WORLD",
        Kind::Material => "MATERIAL",
    }
}
/// The kind of an object's data, by the object's type.
pub(crate) fn data_kind(object_type: &str) -> Option<Kind> {
    Some(match object_type {
        "MESH" => Kind::Mesh,
        "ARMATURE" => Kind::Armature,
        "CURVE" | "SURFACE" | "FONT" => Kind::Curve,
        "CAMERA" => Kind::Camera,
        "LIGHT" => Kind::Light,
        _ => return None,
    })
}
pub(crate) fn kind_of_id_type(t: &str) -> Option<Kind> {
    Some(match t {
        "OBJECT" => Kind::Object,
        "ARMATURE" => Kind::Armature,
        "MESH" => Kind::Mesh,
        "KEY" => Kind::ShapeKeys,
        "CURVE" => Kind::Curve,
        "CAMERA" => Kind::Camera,
        "LIGHT" => Kind::Light,
        "ACTION" => Kind::Action,
        "COLLECTION" => Kind::Collection,
        "WORLD" => Kind::World,
        "MATERIAL" => Kind::Material,
        _ => return None,
    })
}
