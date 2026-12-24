//! What a target of the project's tables means (docs/design.md: Targets), and where it is once the matrices of what it
//! names are known: a point, a gaze's aim, a camera's subject.
//!
//! ```text
//! [x, y, z]                       a world point
//! {prop = "car", point = [..]}    a point in a prop's local frame (follows the prop)
//! {cast = "rin", point = [..]}    a point in a cast member's frame: its model root, at `[[cast]] at`, turned by `yaw` (x its
//!                                 left, y behind it, z up: the model faces -Y); with `bone = ".."` carried by that bone
//! {path = "road:road", s = 640, offset = -6.0 | "fwd1", z = 1.2}   a point beside a set's path: arc length s (m), offset (m
//!                                 left of the centreline, or a lane's name), height above the road
//! "car:road"                      a prop's use point by name (look / rest / grip / sit / anchor / surface / pose)
//! "cast:rin" | "cast:rin.head"    another character's eyes (default) or one of their bones (its semantic name)
//! "camera"                        the active camera
//! ```
//!
//! The scene stays outside: [`Target::read`] says what is meant, the build looks up the matrices, and the functions here
//! place the point on them. Grade A: Blender's 32-bit arithmetic (`mk_base::xf`).

use crate::nums::{Table, float, have, vec3};
use crate::path::Path;
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::{Repr, sorted};
use mk_base::xf::{Matrix4, Vector3};
use serde_json::Value;

/// How far beside a path a point lies: metres left of the centreline, or a lane.
#[derive(Clone, Debug, PartialEq)]
pub enum Beside<'a> {
    Metres(f64),
    Lane(&'a str),
}

/// A target as it was written.
#[derive(Clone, Debug, PartialEq)]
pub enum Target<'a> {
    World(Vector3),
    Prop { name: &'a str, point: Vector3 },
    /// The point is where it is at rest; a `bone` carries it.
    Member { name: &'a str, point: Vector3, bone: Option<&'a str> },
    Path { set: &'a str, path: &'a str, s: f64, beside: Beside<'a>, z: f64 },
    Camera,
    Eyes { name: &'a str },
    Bone { name: &'a str, bone: &'a str },
    Use { prop: &'a str, name: &'a str },
}

impl<'a> Target<'a> {
    pub fn read(v: &'a Value) -> Result<Target<'a>> {
        let none = || anyhow!("cannot resolve target {}", v.repr());
        let text = |v: &'a Value| v.as_str().ok_or_else(none);
        Ok(match v {
            Value::Array(a) if a.len() == 3 => Target::World(point(v)?),
            Value::Object(t) => {
                let at = || t.get("point").map_or(Ok(Vector3::default()), point);
                if let Some(name) = t.get("prop") {
                    Target::Prop { name: text(name)?, point: at()? }
                } else if let Some(name) = t.get("cast") {
                    let bone = have(t, "bone").and_then(Value::as_str).filter(|b| !b.is_empty());
                    Target::Member { name: text(name)?, point: at()?, bone }
                } else if let Some(name) = t.get("path") {
                    let name = text(name)?;
                    let (set, path) = name.split_once(':').unwrap_or((name, ""));
                    let beside = match t.get("offset") {
                        Some(Value::String(lane)) => Beside::Lane(lane),
                        v => Beside::Metres(v.map_or(Ok(0.0), float)?),
                    };
                    let number = |k: &str| t.get(k).map_or(Ok(0.0), float);
                    Target::Path { set, path, s: number("s")?, beside, z: number("z")? }
                } else {
                    return Err(none());
                }
            }
            Value::String(s) if s == "camera" => Target::Camera,
            Value::String(s) => match s.strip_prefix("cast:") {
                Some(who) => match who.split_once('.') {
                    Some((name, bone)) if !bone.is_empty() => Target::Bone { name, bone },
                    who => Target::Eyes { name: who.map_or(&s[5..], |w| w.0) },
                },
                None => {
                    let (prop, name) = s.split_once(':').unwrap_or((s, ""));
                    Target::Use { prop, name }
                }
            },
            _ => return Err(none()),
        })
    }

    /// The cast member it stands on.
    pub fn member(&self) -> Option<&'a str> {
        match *self {
            Target::Member { name, .. } | Target::Eyes { name } | Target::Bone { name, .. } => Some(name),
            _ => None,
        }
    }
}

fn point(v: &Value) -> Result<Vector3> {
    Ok(vec3(v)?.into())
}

/// Where a use point is.
#[derive(Clone, Debug, PartialEq)]
pub enum Place<'a> {
    /// The object it rides stands there.
    Object(&'a str),
    /// In the prop's frame.
    At(Vector3),
    /// In the prop's frame: halfway along an edge.
    Between(Vector3, Vector3),
}

impl Place<'_> {
    /// In the world, `m` the matrix of the prop's root, or of the object it rides.
    pub fn on(&self, m: &Matrix4) -> Vector3 {
        match *self {
            Place::Object(_) => m.translation(),
            Place::At(p) => *m * p,
            Place::Between(a, b) => (*m * a + *m * b) * 0.5f32,
        }
    }
}

/// The use point `name` of the prop `prop` from its card. `exists` says whether an object the card names is in the scene: a
/// point rides only one that is.
pub fn use_point<'a>(card: &'a Table, prop: &str, name: &str, exists: impl Fn(&str) -> bool) -> Result<Place<'a>> {
    let uses = card.get("use").and_then(Value::as_object);
    for kind in ["look", "rest", "grip", "sit", "anchor", "surface", "pose"] {
        for u in uses.and_then(|u| u.get(kind)).and_then(Value::as_array).into_iter().flatten() {
            if u.get("name").and_then(Value::as_str) != Some(name) {
                continue;
            }
            if let Some(ob) = u.get("object").and_then(Value::as_str).filter(|o| !o.is_empty() && exists(o)) {
                return Ok(Place::Object(ob));
            }
            if let Some(p) = ["point", "center", "hip"].into_iter().find_map(|k| u.get(k)) {
                return Ok(Place::At(point(p)?));
            }
            if let (Some(a), Some(b)) = (u.get("a"), u.get("b")) {
                return Ok(Place::Between(point(a)?, point(b)?));
            }
        }
    }
    bail!("{prop}:{name}: prop {} has no use point {}", prop.repr(), name.repr())
}

/// A point of a member that stands `at` in its root's frame at rest, carried by a bone since: `root` and `arm` the world
/// matrices, `bone` the posed bone's and `rest_inverse` its rest matrix's inverse (armature space). None when `arm` has no
/// inverse.
pub fn carried(root: &Matrix4, arm: &Matrix4, bone: &Matrix4, rest_inverse: &Matrix4, at: Vector3) -> Option<Vector3> {
    let p = *root * at;
    Some(*arm * (*bone * *rest_inverse * (arm.inverted()? * p)))
}

/// Between a member's eyes: `ends` its eye bones' heads in armature space (or, without eyes, its head bone's tail).
pub fn between(arm: &Matrix4, ends: impl ExactSizeIterator<Item = Vector3>) -> Vector3 {
    let share = (1.0 / ends.len() as f64) as f32;
    ends.fold(Vector3::default(), |s, p| s + *arm * p) * share
}

/// The point beside a path of a set's card, `written` the target as the project has it.
pub fn beside_path(card: &Table, name: &str, path: &Path, s: f64, beside: &Beside, z: f64, written: &Value) -> Result<Vector3> {
    let off = match *beside {
        Beside::Metres(m) => m,
        Beside::Lane(lane) => {
            let lanes = card.get("paths").and_then(|p| p.get(name)?.get("lanes")?.as_array()).map_or(&[][..], Vec::as_slice);
            let named = |l: &&Value| l.get("name").and_then(Value::as_str) == Some(lane);
            let Some(l) = lanes.iter().rfind(named) else {
                let all = sorted(lanes.iter().filter_map(|l| l.get("name")?.as_str()));
                bail!("target {}: lane {} not in {all}", written.repr(), lane.repr());
            };
            float(crate::nums::need(l.as_object().ok_or_else(|| anyhow!("a lane is a table"))?, "offset")?)?
        }
    };
    let length = path.length;
    if !(0.0..=length).contains(&s) {
        bail!("target {}: s outside the path (0..{length:.0} m)", written.repr());
    }
    Ok(path.offset(s, off, z).into())
}
