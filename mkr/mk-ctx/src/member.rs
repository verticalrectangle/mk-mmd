//! A cast member as the stages see her: what the cast stage imported and what the pose stage left for the later ones.

use crate::rig::BoneMap;
use crate::{Named, Table};
use glam::DVec3;
use mk_base::xf::{Matrix4, Quaternion, Vector3};
use mk_build::fretting::{Note, State};
use mk_build::moves::Marks;
use mk_build::strum;
use mk_scene::ObjectId;
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

/// Left or right. `Sides<T>[side]` holds one thing for each.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Side {
    L,
    R,
}

impl Side {
    pub const BOTH: [Side; 2] = [Side::L, Side::R];

    pub fn right(self) -> bool {
        self == Side::R
    }

    /// `L` or `R`, as tables and bone names write it.
    pub fn letter(self) -> &'static str {
        if self.right() { "R" } else { "L" }
    }

    pub fn read(s: &str) -> Option<Side> {
        Side::BOTH.into_iter().find(|x| x.letter() == s)
    }

    /// `stem.L` / `stem.R`: the semantic name of a bone of this side.
    pub fn of(self, stem: &str) -> String {
        format!("{stem}.{}", self.letter())
    }
}

/// One thing for each side.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sides<T>(pub [T; 2]);

impl<T> std::ops::Index<Side> for Sides<T> {
    type Output = T;
    fn index(&self, s: Side) -> &T {
        &self.0[s as usize]
    }
}

impl<T> std::ops::IndexMut<Side> for Sides<T> {
    fn index_mut(&mut self, s: Side) -> &mut T {
        &mut self.0[s as usize]
    }
}

/// A `[[cast]]` member.
#[derive(Clone, Debug)]
pub struct Member {
    pub name: String,
    /// Her `[[cast]]` table.
    pub spec: Table,
    pub root: ObjectId,
    pub arm: ObjectId,
    /// Her model's mesh objects in the model's order.
    pub meshes: Vec<ObjectId>,
    /// Semantic bone name -> her bone's name (`scene.semantic_map`), read once when she is made.
    pub bones: Arc<BoneMap>,
    /// Her rig record (`rig.json`), when the registry or her table names one.
    pub rig: Option<Arc<Value>>,
    /// The model file the cast stage imported.
    pub pmx: Option<PathBuf>,
    /// What the pose stage keyed under everything later; None for a member it did not pose.
    pub base: Option<BasePose>,
    /// The arm IK's empties of each posed hand.
    pub ik: Sides<Option<ArmIk>>,
    /// The arm rig the pose stage keyed for each hand.
    pub hands: Sides<Option<HandRig>>,
    /// What the pose stage compiled her `[[move]]` entries from (hands let go to strips are compiled again).
    pub moves: Option<MovePlan>,
    /// The seat she sits on.
    pub seat: Option<Seat>,
    /// A fretting hand's grip on a neck: perform rings the strings from it.
    pub necks: Sides<Option<NeckGrip>>,
    /// The bones perform's `twitch` keyed: the sim keeps the flick on a bone it simulates.
    pub twitched: BTreeSet<String>,
    /// Bone -> how far the settled base pose moved its head from rest (world), before any motion strip plays: the moves'
    /// places go with it (a key's `carry`).
    pub carried: Named<Vector3>,
}

impl Member {
    /// A member as the cast stage leaves her: nothing posed yet.
    pub fn new(name: impl Into<String>, spec: Table, root: ObjectId, arm: ObjectId, meshes: Vec<ObjectId>, bones: Arc<BoneMap>) -> Self {
        Member {
            name: name.into(),
            spec,
            root,
            arm,
            meshes,
            bones,
            rig: None,
            pmx: None,
            base: None,
            ik: Sides::default(),
            hands: Sides::default(),
            moves: None,
            seat: None,
            necks: Sides::default(),
            twitched: BTreeSet::new(),
            carried: Named::default(),
        }
    }
}

/// The base pose, held from the end of the settle on.
#[derive(Clone, Debug)]
pub struct BasePose {
    /// Semantic bone (`upper_body`, `upper_body2`, `neck`, `head`) -> the rotation it adds, in the armature's axes.
    pub spine: Named<Quaternion>,
    /// Those composed: how far the chest, the neck and the head have turned.
    pub chain: [Quaternion; 3],
    /// The hips' offset (world).
    pub center: Vector3,
    /// The pelvis's turn, the armature's axes.
    pub lower_body: Quaternion,
    /// How far each foot's IK goal stands from rest (world), where the pose places it.
    pub feet: Sides<Option<Vector3>>,
    /// Degrees each foot is turned out, where the pose turns it.
    pub toes: Sides<Option<f64>>,
}

/// An arm's IK goal and elbow pole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ArmIk {
    pub target: ObjectId,
    pub pole: ObjectId,
}

/// The arm rig of one posed hand.
#[derive(Clone, Debug)]
pub struct HandRig {
    pub ik: ArmIk,
    /// The forearm's bone, and the rotation that bends it toward the front before the IK solves.
    pub fore: String,
    pub bend: Quaternion,
    /// World to what the goal's keys are relative to.
    pub par_inv: Matrix4,
    /// The bone the goal rides, and that bone's head frame in the settled pose; None for a goal that rides none.
    pub ride: Option<(String, Matrix4)>,
    /// Where the pole stands: in its parent's frame, in the world, and world to what its keys are relative to.
    pub pole_loc: Vector3,
    pub pole_world: Vector3,
    pub pole_inv: Matrix4,
    /// The hand's own table, moves and `steady` laid in.
    pub hand: Table,
    /// World directions: the member's back, and outward on this side.
    pub back: Vector3,
    pub out_dir: Vector3,
    /// (bone, constraint, its full influence) of the arm's IK constraints.
    pub full: Vec<(String, String, f64)>,
    /// A plucking hand's stations.
    pub pluck: Option<Pluck>,
}

/// Where a plucking hand goes for each string.
#[derive(Clone, Debug)]
pub struct Pluck {
    /// By string number.
    pub stations: Vec<(i64, Station)>,
    /// The string the hand settles on.
    pub first: i64,
}

#[derive(Clone, Debug)]
pub struct Station {
    /// The IK goal, in the world and in its parent's frame.
    pub goal: Matrix4,
    pub local: Matrix4,
    /// Every finger bone's rotation, bone-local.
    pub bones: Named<Quaternion>,
    /// Each plucking finger in each pose.
    pub poses: Vec<(strum::Pluck, strum::Pose, Named<Quaternion>)>,
    /// Where each fingertip is across the string in each pose, metres.
    pub travel: Vec<(strum::Pluck, strum::Travel)>,
    /// The tip's way across the string over a swing into each pose, by even steps of the swing.
    pub curves: Vec<(strum::Pluck, strum::Pose, Vec<f64>)>,
}

/// A fretting hand on an instrument's neck.
#[derive(Clone, Debug)]
pub struct NeckGrip {
    pub prop: String,
    /// The card's neck entry.
    pub entry: Table,
    /// The shapes it holds in time.
    pub states: Vec<State>,
    /// Metres a pressing finger pushes the string in.
    pub press: f64,
    /// The notes of a line it plays; None when it plays none.
    pub placed: Option<Vec<Note>>,
}

/// Where a member sits.
#[derive(Clone, Debug)]
pub struct Seat {
    /// The hips' place and the way they face, world.
    pub hip: Vector3,
    pub facing: Vector3,
    pub floor_z: f64,
    /// Degrees the pelvis tips back, and the back leans.
    pub pelvis: f64,
    pub back: f64,
    /// The prop sat on; None for a seat given as points.
    pub prop: Option<String>,
}

/// The distance from points in the member's own frame to her body.
pub type Clearance = Arc<dyn Fn(&[DVec3]) -> f64 + Send + Sync>;

/// What a member's moves were compiled from.
#[derive(Clone)]
pub struct MovePlan {
    /// The `[[move.<cast>]]` entries, their targets read into her frame.
    pub entries: Vec<Value>,
    pub marks: Marks,
    /// Clip seconds.
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    /// Degrees her root is turned.
    pub yaw: f64,
    /// Her body with, and without, what yields to a hand.
    pub clear: Clearance,
    pub cloth: Clearance,
    /// The semantic wink morph that shuts each eye; None when it cannot be told.
    pub winks: Option<Sides<String>>,
    pub props: Named<MoveProp>,
    /// Clip seconds [from, to] each hand is let go to the strips.
    pub free: Sides<Vec<(f64, f64)>>,
    /// The props the moves hold.
    pub held: Named<HeldProp>,
}

impl std::fmt::Debug for MovePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MovePlan").field("entries", &self.entries).field("free", &self.free).field("held", &self.held).finish_non_exhaustive()
    }
}

/// A prop a move plays with, as the moves read it.
#[derive(Clone, Debug)]
pub struct MoveProp {
    pub card_use: Table,
    /// Its lowest and highest corner in its own frame.
    pub bounds: Option<(DVec3, DVec3)>,
    pub scale: f64,
}

/// How a move holds a prop.
#[derive(Clone, Debug)]
pub enum HeldProp {
    /// In a fist: the prop's frame in the hand's.
    Wrist { side: Side, rel: Matrix4 },
    /// Against the chest: the prop's frame in the member's own.
    Chest { pose: Matrix4 },
}
