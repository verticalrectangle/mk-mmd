//! Target references, used across the build's tables. A table's reference is read and checked once ([`Target::read`]) and
//! then asked for on one frame ([`Target::point`]) or on every frame of a walk ([`Target::ask`], [`Target::points`]).
//!
//! - `[x, y, z]`: a world point;
//! - `{prop = "car", point = [..]}`: a point in a prop's local frame (it follows the prop);
//! - `{cast = "ann", point = [..], bone = ".."}`: a point in a member's frame: her model root, at `[[cast]] at`, turned by
//!   `yaw` (x her left, y behind her, z up), so a pose, a gaze or a camera written with it keeps working when she is moved.
//!   Read where the root stands when the stage asks. With `bone` it is given at rest and carried by the bone;
//! - `{path = "road:road", s = 640, offset = -6.0 | "fwd1", z = 1.2}`: a point beside a set's path: arc length (m), metres
//!   left of the centreline or a lane's name, height above the road;
//! - `"car:road"`: a use point of a prop's card by name (look, rest, grip, sit, anchor, surface, pose);
//! - `"cast:ann"` | `"cast:ann.head"`: her eyes (default) or one of her bones;
//! - `"camera"`: the active camera.
//!
//! Grade A: 32-bit arithmetic in Blender's order.

use crate::ctx::Ctx;
use crate::rig::{resolve_bone, rest};
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::Repr;
use mk_base::xf::{Matrix4, Vector3};
use mk_build::targets::{Place, Target as Written, beside_path, between, carried, use_point};
use mk_scene::{Object, ObjectId, Request, Sample, Scene, Then};
use serde_json::Value;

/// A reference read: which objects it follows and how.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// A world point.
    Fixed(Vector3),
    /// A point of an object's own frame.
    On { object: ObjectId, point: Vector3 },
    /// Halfway between two points of an object's own frame.
    Between { object: ObjectId, a: Vector3, b: Vector3 },
    /// Where an object stands.
    Origin(ObjectId),
    /// A point given in the member's frame at rest, carried by a bone's move since.
    Carried { root: ObjectId, arm: ObjectId, bone: String, rest_inverse: Matrix4, point: Vector3 },
    /// The middle of the heads of some bones (the eyes).
    Heads { arm: ObjectId, bones: Vec<String> },
    /// A bone's tail: the head's, of a model without eye bones.
    Tail { arm: ObjectId, bone: String },
}

impl Target {
    /// Reads a table's reference against the members, props and sets there are.
    pub fn read(ctx: &mut Ctx, v: &Value) -> Result<Target> {
        let at = || v.as_str().map_or_else(|| format!("target {}", v.repr()), str::to_owned);
        let written = Written::read(v)?;
        if let Some(name) = written.member() {
            let m = ctx.cast.get(name).ok_or_else(|| anyhow!("{}: no cast member {}", at(), name.repr()))?;
            let bone = |b: &str| resolve_bone(&ctx.sc, m.arm, &m.bones, b);
            return Ok(match written {
                Written::Member { point, bone: Some(b), .. } => {
                    let bone = bone(b).map_err(|e| anyhow!("{}: {e}", at()))?;
                    let rest_inverse = rest(&ctx.sc, m.arm, &bone)?.inverted().ok_or_else(singular)?;
                    Target::Carried { root: m.root, arm: m.arm, bone, rest_inverse, point }
                }
                Written::Member { point, .. } => Target::On { object: m.root, point },
                Written::Bone { bone: b, .. } => Target::Heads { arm: m.arm, bones: vec![bone(b)?] },
                _ => {
                    let eyes: Vec<String> = ["eye.L", "eye.R"].iter().filter_map(|k| m.bones.get(k)).map(str::to_owned).collect();
                    if eyes.is_empty() {
                        Target::Tail { arm: m.arm, bone: m.bones.need("head")?.to_owned() }
                    } else {
                        Target::Heads { arm: m.arm, bones: eyes }
                    }
                }
            });
        }
        match written {
            Written::World(p) => Ok(Target::Fixed(p)),
            Written::Prop { name, point } => {
                let p = ctx.props.get(name).ok_or_else(|| anyhow!("{}: no prop {}", at(), name.repr()))?;
                Ok(Target::On { object: p.root, point })
            }
            Written::Camera => {
                ctx.camera_aimed = true;
                ctx.sc.camera().map(Target::Origin).ok_or_else(|| {
                    anyhow!(
                        "target \"camera\": there is no camera yet (the shots stage makes them), so `camera` is only valid in \
                         a [[light]] `look` (the lights stage runs after shots) or in a stage after shots, and the project \
                         needs a [[shot]]"
                    )
                })
            }
            Written::Use { prop, name } => {
                let p = ctx.props.get(prop).ok_or_else(|| anyhow!("cannot resolve target {}", v.repr()))?;
                let object = |o: &str| ctx.sc.find::<Object>(o);
                Ok(match use_point(&p.card, prop, name, |o| object(o).is_some())? {
                    Place::Object(o) => Target::Origin(object(o).expect("use_point asked whether it exists")),
                    Place::At(point) => Target::On { object: p.root, point },
                    Place::Between(a, b) => Target::Between { object: p.root, a, b },
                })
            }
            _ => path_point(ctx, v).map(Target::Fixed),
        }
    }

    /// Whether it stays where it is on every frame.
    pub fn is_fixed(&self) -> bool {
        matches!(self, Target::Fixed(_))
    }

    /// Add to a walk's request what [`points`](Self::points) reads.
    pub fn ask(&self, req: &mut Request) {
        match self {
            Target::Fixed(_) => {}
            Target::On { object, .. } | Target::Between { object, .. } | Target::Origin(object) => {
                req.world(*object);
            }
            Target::Carried { root, arm, bone, .. } => {
                req.world(*root).world(*arm).bones(*arm, &[bone], true, false, false);
            }
            Target::Heads { arm, bones } => {
                req.world(*arm).bones(*arm, bones, false, true, false);
            }
            Target::Tail { arm, bone } => {
                req.world(*arm).bones(*arm, &[bone], false, false, true);
            }
        }
    }

    /// Its world point on every frame of a walk that was asked for it.
    pub fn points(&self, got: &Sample) -> Result<Vec<Vector3>> {
        let on = |object: &ObjectId, f: &dyn Fn(&Matrix4) -> Vector3| -> Result<Vec<Vector3>> {
            Ok(got.matrix_world(*object)?.iter().map(f).collect())
        };
        match self {
            Target::Fixed(p) => Ok(vec![*p; got.frames.len()]),
            Target::On { object, point } => on(object, &|w| Place::At(*point).on(w)),
            Target::Between { object, a, b } => on(object, &|w| Place::Between(*a, *b).on(w)),
            Target::Origin(object) => on(object, &Matrix4::translation),
            Target::Carried { root, arm, bone, rest_inverse, point } => {
                let (r, a, bones) = (got.matrix_world(*root)?, got.matrix_world(*arm)?, got.bones(*arm)?);
                let (n, c) = (bones.names.len(), bones.index(bone)?);
                r.iter()
                    .zip(a)
                    .enumerate()
                    .map(|(f, (r, a))| {
                        carried(r, a, &bones.matrix[f * n + c], rest_inverse, *point).ok_or_else(singular)
                    })
                    .collect()
            }
            Target::Heads { arm, bones } => {
                let (a, got) = (got.matrix_world(*arm)?, got.bones(*arm)?);
                let at = bones.iter().map(|b| got.index(b)).collect::<Result<Vec<_>>>()?;
                let n = got.names.len();
                Ok(a.iter()
                    .enumerate()
                    .map(|(f, a)| between(a, at.iter().map(|c| Vector3::from(got.head[f * n + c]))))
                    .collect())
            }
            Target::Tail { arm, bone } => {
                let (a, got) = (got.matrix_world(*arm)?, got.bones(*arm)?);
                let (n, c) = (got.names.len(), got.index(bone)?);
                Ok(a.iter().enumerate().map(|(f, a)| *a * Vector3::from(got.tail[f * n + c])).collect())
            }
        }
    }

    /// Its world point where the scene stands (go to a frame first when it moves).
    pub fn point(&self, sc: &mut Scene) -> Result<Vector3> {
        if let Target::Fixed(p) = self {
            return Ok(*p);
        }
        let mut req = Request::new();
        self.ask(&mut req);
        let frame = f64::from(sc.frame_current());
        Ok(self.points(&sc.sample_as(&req, &[frame], Then::Back, false)?)?[0])
    }
}

/// A reference's world point where the scene stands: read and asked for once.
pub fn point(ctx: &mut Ctx, v: &Value) -> Result<Vector3> {
    Target::read(ctx, v)?.point(&mut ctx.sc)
}

/// `{path = "set:path", s, offset (m or a lane's name), z}`: a point beside a set's path, in the world.
pub fn path_point(ctx: &mut Ctx, v: &Value) -> Result<Vector3> {
    let Written::Path { set, path, s, beside, z } = Written::read(v)? else { bail!("cannot resolve target {}", v.repr()) };
    let st = ctx.sets.get_mut(set).filter(|s| s.path_card(path).is_some());
    let st = st.ok_or_else(|| anyhow!("target {}: no path {} on set {}", v.repr(), path.repr(), set.repr()))?;
    let line = st.path(&mut ctx.sc, path)?;
    beside_path(&st.card, path, &line, s, &beside, z, v)
}

fn singular() -> anyhow::Error {
    anyhow!("Matrix.invert(ed): matrix does not have an inverse")
}
