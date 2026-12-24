//! What the evaluator resolves once, in `Evaluator::new`: every object's and pose bone's channels as slots or stored
//! values, parents, constraint stacks with their settings parsed and their targets as indices, IK constraints.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};

use crate::anim::Animation;
use crate::bone::{BoneRest, BoneRest32, InheritScale};
use crate::con_copy::{self, CopyLocation, CopyRotation, CopyTransforms, Transformation};
use crate::con_more::{ChildOf, CopyScale, LimitDistance, Limits};
use crate::con_track::{LimitRotation, LockAxis, TrackAxis, UpAxis};
use crate::conspace::Space;
use crate::frame::Unsupported;
use crate::follow_path;
use crate::math::{DMat4, DVec3, EulerOrder, RotationMode, mat4_rows};
use crate::object::ParentKind;
use crate::scene::{self, Constraint, Generic, Scene};
use crate::values::quote;

/// A scalar input: an animated slot, or the value the scene stores.
#[derive(Clone, Copy, Debug)]
pub(super) struct Src {
    slot: u32,
    value: f64,
}

/// The same on every frame: an animated one's stored value is not read.
impl PartialEq for Src {
    fn eq(&self, o: &Src) -> bool {
        self.slot == o.slot && (self.slot != Src::STORED || self.value.to_bits() == o.value.to_bits())
    }
}

impl Src {
    const STORED: u32 = u32::MAX;

    /// The same source with another stored value (a derived evaluator's: `Evaluator::derive`).
    pub(super) fn with_value(self, value: f64) -> Src {
        Src { value, ..self }
    }

    #[inline]
    pub fn get(&self, slots: &[f64]) -> f64 {
        if self.slot == Self::STORED { self.value } else { slots[self.slot as usize] }
    }

    /// The slot it reads, if animated.
    pub fn slot(&self) -> Option<usize> {
        (self.slot != Self::STORED).then_some(self.slot as usize)
    }
}

/// A constraint's influence: its slot when animated (an F-curve, a driver, the NLA), else the stored influence.
pub(super) type Inf = Src;

/// What a constraint reads: an object's world matrix, or a pose bone's matrix moved by `head_tail`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Target {
    Object(usize),
    /// `arm` indexes `Evaluator::arms` (`Layout::armatures`).
    Bone { arm: usize, bone: usize, head_tail: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum ConKind {
    CopyTransforms(CopyTransforms),
    CopyRotation(CopyRotation, EulerOrder),
    CopyLocation(CopyLocation),
    Transformation(Transformation, EulerOrder),
    LimitRotation(LimitRotation, EulerOrder),
    DampedTrack(TrackAxis),
    LockedTrack(TrackAxis, LockAxis),
    TrackTo(TrackAxis, UpAxis, bool),
    /// The target's rotation order, the owner's.
    ChildOf(ChildOf, EulerOrder, EulerOrder),
    LimitLocation(Limits),
    LimitScale(Limits),
    CopyScale(CopyScale),
    LimitDistance(LimitDistance),
    FollowPath(Box<FollowCurve>),
}

/// A Follow Path constraint: its settings, its animated ones, and its curve's path (built once: its points are not
/// animated) and time.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FollowCurve {
    pub con: follow_path::FollowPath,
    pub offset_factor: Src,
    pub offset: Src,
    pub path: Option<follow_path::Path>,
    pub eval_time: Src,
    pub path_duration: f64,
    pub use_path_clamp: bool,
}

impl ConKind {
    /// Its result is the owner's world matrix whatever its owner space (Child Of, measured; Follow Path).
    pub fn world_result(&self) -> bool {
        matches!(self, ConKind::ChildOf(..) | ConKind::FollowPath(..))
    }
}

/// A constraint of a stack, ready to run.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Con {
    pub kind: ConKind,
    pub influence: Inf,
    pub owner_space: Space,
    pub target_space: Space,
    pub target: Option<Target>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum ObjParent {
    Object(usize),
    /// The armature object, its index in `arms`, the bone.
    Bone { object: usize, arm: usize, bone: usize },
}

#[derive(Clone, PartialEq)]
pub(super) struct ObjectNode {
    /// Evaluated (else its saved `matrix_world` holds: not in the scene, or a parent kind not implemented).
    pub live: bool,
    pub saved: DMat4,
    pub mode: RotationMode,
    /// location 0..3, rotation_euler 3..6, rotation_quaternion (w, x, y, z) 6..10, rotation_axis_angle 10..14,
    /// scale 14..17, delta_location 17..20, delta_rotation_euler 20..23, delta_rotation_quaternion 23..27,
    /// delta_scale 27..30.
    pub ch: [Src; 30],
    pub parent: Option<ObjParent>,
    pub parent_inverse: DMat4,
    pub constraints: Vec<Con>,
    /// Its index in `arms` for an armature object of the layout.
    pub arm: Option<usize>,
    /// Its keyed `hide_viewport`, when nothing evaluated needs it: on a frame where it is true the object is not
    /// evaluated (it keeps what the `Frame` holds: its last evaluated matrix when frames are walked in order).
    pub hide: Option<Src>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum RotSrc {
    Quaternion([Src; 4]),
    Euler([Src; 3], EulerOrder),
    AxisAngle([Src; 4]),
}

#[derive(Clone, PartialEq)]
pub(super) struct BoneNode {
    pub parent: Option<usize>,
    pub rest: BoneRest,
    /// The rest as Blender stores it in 32 bits (`bone.matrix`, `bone.head`): the bit-exact path's.
    pub rest32: BoneRest32,
    pub use_relative_parent: bool,
    pub location: [Src; 3],
    pub rotation: RotSrc,
    pub scale: [Src; 3],
    pub constraints: Vec<Con>,
    /// The bone has constraints (IK included): Blender then puts a connected bone's head back after them.
    pub has_constraints: bool,
}

/// An IK constraint (the first active one of a bone's stack).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct IkCon {
    pub label: String,
    /// The owner bone.
    pub owner: usize,
    pub chain_count: u32,
    pub use_tail: bool,
    pub iterations: u32,
    pub target: Target,
    pub pole: Option<Target>,
    pub pole_angle: f64,
    pub weight: f64,
    pub orient_weight: f64,
    pub use_location: bool,
    pub use_rotation: bool,
    pub use_stretch: bool,
    pub influence: Inf,
}

#[derive(Clone, PartialEq)]
pub(super) struct Arm {
    /// Index into `Scene::objects`.
    pub object: usize,
    /// `pose_position` `REST`: every bone at its rest, no constraints, no IK.
    pub rest_position: bool,
    /// Shared by the evaluators derived from one another (an arm built again has new ones).
    pub bones: std::sync::Arc<Vec<BoneNode>>,
    pub iks: Vec<IkCon>,
}

/// What `build` gives.
pub(super) struct Built {
    pub objects: Vec<ObjectNode>,
    pub arms: Vec<Arm>,
    pub unsupported: Vec<Unsupported>,
    /// Per object: in the scene but outside Blender's depsgraph (disabled in viewports and needed by nothing): none
    /// of its animation applies, every property of it holds as saved.
    pub outside: Vec<bool>,
    /// Per object: evaluated as its record and parent kind have it, before the depsgraph's membership
    /// ([`flags`]) is decided: what [`extend`] starts from.
    pub pre_live: Vec<bool>,
}

struct Ctx<'s> {
    scene: &'s Scene,
    anim: &'s Animation<'s>,
    object_index: HashMap<&'s str, usize>,
    /// Scene object index to `arms` index.
    arm_of: HashMap<usize, usize>,
    /// Per arm, its index in `Scene::armatures`.
    datas: Vec<usize>,
    /// Per arm, bone name to index (made on first use: a derive reads a few arms').
    bone_index: Vec<std::cell::OnceCell<HashMap<&'s str, usize>>>,
    unsupported: Vec<Unsupported>,
    /// Animated constraint settings read per frame: (object, path).
    consumed: std::cell::RefCell<Vec<(String, String)>>,
}

impl<'s> Ctx<'s> {
    /// Arm `arm`'s bones by name.
    fn bones(&self, arm: usize) -> &HashMap<&'s str, usize> {
        self.bone_index[arm].get_or_init(|| self.scene.armatures[self.datas[arm]].bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect())
    }

    fn unsupported(&mut self, what: String, why: impl Into<String>) {
        self.unsupported.push(Unsupported { what, why: why.into() });
    }

    fn src(&self, owner: &scene::Owner, path: &str, index: usize, value: f64) -> Src {
        match self.anim.slot(owner, path, index) {
            Some(s) => Src { slot: s as u32, value },
            None => Src { slot: Src::STORED, value },
        }
    }

    fn srcs<const N: usize>(&self, owner: &scene::Owner, path: &str, values: [f64; N]) -> [Src; N] {
        std::array::from_fn(|i| self.src(owner, path, i, values[i]))
    }

    /// A target as indices; `Ok(None)` when it has none (Blender skips such a constraint).
    fn target(&self, object: Option<&str>, subtarget: &str, head_tail: f64, what: &str) -> Result<Option<Target>> {
        let Some(name) = object else { return Ok(None) };
        let &o = self.object_index.get(name).ok_or_else(|| anyhow!("{what}: no object '{name}'"))?;
        if subtarget.is_empty() || self.scene.objects[o].kind != "ARMATURE" {
            return Ok(Some(Target::Object(o)));
        }
        let &arm = self.arm_of.get(&o).ok_or_else(|| anyhow!("{what}: armature '{name}' is not in the scene"))?;
        let &bone = self.bones(arm)
            .get(subtarget)
            .ok_or_else(|| anyhow!("{what}: armature '{name}' has no bone '{subtarget}'"))?;
        Ok(Some(Target::Bone { arm, bone, head_tail }))
    }

    /// A constraint target's rotation mode: its pose bone's for a bone target, else its object's.
    fn target_mode(&self, c: &Constraint) -> Result<&str> {
        let name = c.target.as_deref().ok_or_else(|| anyhow!("no target"))?;
        let &o = self.object_index.get(name).ok_or_else(|| anyhow!("no object '{name}'"))?;
        let ob = &self.scene.objects[o];
        if !c.subtarget.is_empty() && ob.kind == "ARMATURE" {
            if let Some(pb) = ob.pose.as_ref().and_then(|p| p.bones.iter().find(|b| b.name == c.subtarget)) {
                return Ok(&pb.rotation_mode);
            }
        }
        Ok(&ob.rotation_mode)
    }

    /// A followed curve's path (its first spline as saved, built once) and time: `Err` when its points, tilts or
    /// radii are animated or hooked (the path would move).
    fn follow_curve(&self, name: &str) -> Result<(Option<follow_path::Path>, Src, f64, bool)> {
        let &o = self.object_index.get(name).ok_or_else(|| anyhow!("no object '{name}'"))?;
        let ob = &self.scene.objects[o];
        let data = ob.data.as_deref().filter(|_| ob.kind == "CURVE").ok_or_else(|| anyhow!("target '{name}' is not a curve"))?;
        let cu = self.scene.curve(data)?;
        if self.anim.slots().iter().any(|s| {
            let w = &self.scene.anim[s.owner].owner;
            w.collection == "curves" && w.name == data && w.embedded.is_none() && s.path.starts_with("splines[")
        }) {
            bail!("Follow Path along curve '{data}' whose points are animated (its path is built from the saved points)");
        }
        for m in ob.modifiers.iter().filter(|m| m.kind == "HOOK") {
            if !m.i64s("vertex_indices")?.is_empty() && m.bool("show_viewport")? {
                bail!("Follow Path along curve object '{name}' whose hooks move points");
            }
        }
        use follow_path::{ControlPoint, HandleType, Interpolation, SplineType};
        let splines = cu
            .splines
            .iter()
            .take(1)
            .map(|s| -> Result<follow_path::Spline> {
                let kind = SplineType::from_name(&s.kind)?;
                let points = if kind == SplineType::Bezier {
                    s.bezier_points
                        .iter()
                        .map(|p| -> Result<ControlPoint> {
                            Ok(ControlPoint {
                                co: DVec3::from(p.co),
                                w: 1.0,
                                handle_left: DVec3::from(p.handle_left),
                                handle_right: DVec3::from(p.handle_right),
                                handle_left_type: HandleType::from_name(&p.handle_left_type)?,
                                handle_right_type: HandleType::from_name(&p.handle_right_type)?,
                                tilt: p.tilt,
                                radius: p.radius,
                            })
                        })
                        .collect::<Result<_>>()?
                } else {
                    s.points
                        .iter()
                        .map(|p| ControlPoint {
                            co: DVec3::new(p.co[0], p.co[1], p.co[2]),
                            w: p.co[3],
                            handle_left: DVec3::ZERO,
                            handle_right: DVec3::ZERO,
                            handle_left_type: HandleType::Free,
                            handle_right_type: HandleType::Free,
                            tilt: p.tilt,
                            radius: p.radius,
                        })
                        .collect()
                };
                Ok(follow_path::Spline {
                    kind,
                    points,
                    use_cyclic_u: s.bool("use_cyclic_u")?,
                    resolution_u: s.i64("resolution_u")?.max(0) as u32,
                    order_u: s.i64("order_u")?.max(0) as u32,
                    use_endpoint_u: s.bool("use_endpoint_u")?,
                    use_bezier_u: s.bool("use_bezier_u")?,
                    tilt_interpolation: Interpolation::from_name(s.str("tilt_interpolation")?)?,
                    radius_interpolation: Interpolation::from_name(s.str("radius_interpolation")?)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let settings = follow_path::CurveSettings {
            twist_mode: follow_path::TwistMode::from_name(cu.str("twist_mode")?)?,
            twist_smooth: cu.f64("twist_smooth")?,
            is_3d: cu.str("dimensions")? == "3D",
        };
        let path = follow_path::Path::new(&splines, &settings)?;
        let owner = scene::Owner { collection: "curves".into(), name: data.into(), embedded: None };
        let eval_time = self.src(&owner, "eval_time", 0, cu.f64("eval_time")?);
        Ok((path, eval_time, cu.f64("path_duration")?, cu.bool("use_path_clamp")?))
    }

    /// A constraint's influence source (`prefix`: `pose.bones["b"].` for a bone's constraint, else empty).
    fn influence(&self, owner: &scene::Owner, prefix: &str, c: &Constraint) -> Inf {
        self.src(owner, &format!("{prefix}constraints[{}].influence", quote(&c.name)), 0, c.influence)
    }

    /// One non-IK constraint parsed; `Ok(None)` for one Blender skips (muted, no influence, invalid, no target), an
    /// `Err` for a setting no module implements (the caller makes it an `Unsupported`).
    fn constraint(&self, c: &Constraint, owner: &scene::Owner, prefix: &str, owner_mode: &str, inf: Inf, what: &str) -> Result<Option<Con>> {
        if skipped(c, inf) {
            return Ok(None);
        }
        let mut owner_space = Space::from_name(c.str("owner_space")?)?;
        let mut target_space = Space::from_name(c.str("target_space")?)?;
        let owner_order = EulerOrder::of_rotation_mode(owner_mode)?;
        let flags = |p: &str| -> Result<[bool; 3]> { Ok([c.bool(&format!("{p}x"))?, c.bool(&format!("{p}y"))?, c.bool(&format!("{p}z"))?]) };
        let kind = match c.kind.as_str() {
            "COPY_TRANSFORMS" => ConKind::CopyTransforms(CopyTransforms {
                mix_mode: con_copy::TransformsMix::from_name(c.str("mix_mode")?)?,
                remove_target_shear: c.bool("remove_target_shear")?,
            }),
            "COPY_ROTATION" => ConKind::CopyRotation(
                CopyRotation {
                    use_axis: flags("use_")?,
                    invert: flags("invert_")?,
                    mix_mode: con_copy::RotationMix::from_name(c.str("mix_mode")?)?,
                    euler_order: EulerOrder::setting(c.str("euler_order")?)?,
                },
                owner_order,
            ),
            "COPY_LOCATION" => ConKind::CopyLocation(CopyLocation {
                use_axis: flags("use_")?,
                invert: flags("invert_")?,
                use_offset: c.bool("use_offset")?,
            }),
            "TRANSFORM" => {
                use con_copy::TransformChannel as Ch;
                let map_from = Ch::from_name(c.str("map_from")?)?;
                let map_to = Ch::from_name(c.str("map_to")?)?;
                let suffix = |ch| match ch {
                    Ch::Location => "",
                    Ch::Rotation => "_rot",
                    Ch::Scale => "_scale",
                };
                let xyz = |p: &str, s: &str| -> Result<[f64; 3]> {
                    Ok([c.f64(&format!("{p}x{s}"))?, c.f64(&format!("{p}y{s}"))?, c.f64(&format!("{p}z{s}"))?])
                };
                ConKind::Transformation(
                    Transformation {
                        map_from,
                        from_min: xyz("from_min_", suffix(map_from))?,
                        from_max: xyz("from_max_", suffix(map_from))?,
                        from_rotation_mode: con_copy::FromRotationMode::from_name(c.str("from_rotation_mode")?)?,
                        map_to,
                        to_min: xyz("to_min_", suffix(map_to))?,
                        to_max: xyz("to_max_", suffix(map_to))?,
                        map_to_from: [
                            con_copy::axis_from_name(c.str("map_to_x_from")?)?,
                            con_copy::axis_from_name(c.str("map_to_y_from")?)?,
                            con_copy::axis_from_name(c.str("map_to_z_from")?)?,
                        ],
                        to_euler_order: EulerOrder::setting(c.str("to_euler_order")?)?,
                        mix_mode: con_copy::LocationMix::from_name(c.str("mix_mode")?)?,
                        mix_mode_rot: con_copy::TransformRotationMix::from_name(c.str("mix_mode_rot")?)?,
                        mix_mode_scale: con_copy::ScaleMix::from_name(c.str("mix_mode_scale")?)?,
                        use_motion_extrapolate: c.bool("use_motion_extrapolate")?,
                    },
                    owner_order,
                )
            }
            "LIMIT_ROTATION" => ConKind::LimitRotation(
                LimitRotation {
                    use_limit: flags("use_limit_")?,
                    min: [c.f64("min_x")?, c.f64("min_y")?, c.f64("min_z")?],
                    max: [c.f64("max_x")?, c.f64("max_y")?, c.f64("max_z")?],
                    euler_order: EulerOrder::setting(c.str("euler_order")?)?,
                    use_legacy_behavior: c.bool("use_legacy_behavior")?,
                },
                owner_order,
            ),
            "DAMPED_TRACK" => ConKind::DampedTrack(TrackAxis::from_blender(c.str("track_axis")?)?),
            "LOCKED_TRACK" => ConKind::LockedTrack(
                TrackAxis::from_blender(c.str("track_axis")?)?,
                LockAxis::from_blender(c.str("lock_axis")?)?,
            ),
            "TRACK_TO" => ConKind::TrackTo(
                TrackAxis::from_blender(c.str("track_axis")?)?,
                UpAxis::from_blender(c.str("up_axis")?)?,
                c.bool("use_target_z")?,
            ),
            "CHILD_OF" => {
                if c.bool("set_inverse_pending")? {
                    bail!("Child Of set_inverse_pending (an inverse Blender sets at its first evaluation) is not implemented");
                }
                ConKind::ChildOf(
                    ChildOf {
                        use_location: flags("use_location_")?,
                        use_rotation: flags("use_rotation_")?,
                        use_scale: flags("use_scale_")?,
                        inverse_matrix: c.mat4("inverse_matrix")?,
                        set_inverse_pending: false,
                    },
                    EulerOrder::of_rotation_mode(self.target_mode(c)?)?,
                    owner_order,
                )
            }
            "LIMIT_LOCATION" | "LIMIT_SCALE" => {
                let l = Limits {
                    use_min: flags("use_min_")?,
                    use_max: flags("use_max_")?,
                    min: [c.f64("min_x")?, c.f64("min_y")?, c.f64("min_z")?],
                    max: [c.f64("max_x")?, c.f64("max_y")?, c.f64("max_z")?],
                };
                if c.kind == "LIMIT_LOCATION" { ConKind::LimitLocation(l) } else { ConKind::LimitScale(l) }
            }
            "COPY_SCALE" => ConKind::CopyScale(CopyScale {
                use_axis: flags("use_")?,
                power: c.f64("power")?,
                use_make_uniform: c.bool("use_make_uniform")?,
                use_offset: c.bool("use_offset")?,
                use_add: c.bool("use_add")?,
            }),
            "LIMIT_DISTANCE" => {
                let distance = c.f64("distance")?;
                if distance == 0.0 {
                    bail!("Limit Distance of distance 0 (Blender sets it at its first evaluation) is not implemented");
                }
                ConKind::LimitDistance(LimitDistance { distance, limit_mode: crate::con_more::LimitMode::from_name(c.str("limit_mode")?)? })
            }
            "FOLLOW_PATH" => {
                // Follow Path works on world matrices whatever its spaces.
                (owner_space, target_space) = (Space::World, Space::World);
                let setting = |name: &str| -> Result<Src> {
                    let path = format!("{prefix}constraints[{}].{name}", quote(&c.name));
                    self.consumed.borrow_mut().push((owner.name.clone(), path.clone()));
                    Ok(self.src(owner, &path, 0, c.f64(name)?))
                };
                let curve = c.target.as_deref().ok_or_else(|| anyhow!("{what}: no curve"))?;
                let (path, eval_time, path_duration, use_path_clamp) = self.follow_curve(curve)?;
                ConKind::FollowPath(Box::new(FollowCurve {
                    con: follow_path::FollowPath {
                        use_fixed_location: c.bool("use_fixed_location")?,
                        offset_factor: 0.0,
                        offset: 0.0,
                        use_curve_follow: c.bool("use_curve_follow")?,
                        forward_axis: follow_path::ForwardAxis::from_name(c.str("forward_axis")?)?,
                        up_axis: follow_path::UpAxis::from_name(c.str("up_axis")?)?,
                        use_curve_radius: c.bool("use_curve_radius")?,
                    },
                    offset_factor: setting("offset_factor")?,
                    offset: setting("offset")?,
                    path,
                    eval_time,
                    path_duration,
                    use_path_clamp,
                }))
            }
            other => bail!("constraint type {other} is not implemented"),
        };
        let target = if matches!(kind, ConKind::LimitRotation(..) | ConKind::LimitLocation(..) | ConKind::LimitScale(..)) {
            None
        } else {
            let head_tail = if c.has("head_tail") { c.f64("head_tail")? } else { 0.0 };
            let Some(t) = self.target(c.target.as_deref(), &c.subtarget, head_tail, what)? else {
                return Ok(None);
            };
            if let Target::Bone { arm, bone, .. } = t {
                if c.has("use_bbone_shape") && c.bool("use_bbone_shape")? {
                    let segments = self.scene.armatures[self.datas[arm]].bones[bone].bbone_segments;
                    if segments > 1 {
                        bail!("use_bbone_shape on a target bone of {segments} B-Bone segments is not implemented");
                    }
                }
            }
            Some(t)
        };
        Ok(Some(Con { kind, influence: inf, owner_space, target_space, target }))
    }

    fn ik(&self, c: &Constraint, owner: usize, inf: Inf, what: &str) -> Result<Option<IkCon>> {
        // An IK of influence 0 stays in its tree (measured): only a muted or invalid one is left out.
        if c.mute || invalid(c) {
            return Ok(None);
        }
        let Some(target) = self.target(c.target.as_deref(), &c.subtarget, 0.0, what)? else { return Ok(None) };
        if c.str("ik_type")? != "COPY_POSE" {
            bail!("IK ik_type {} is not implemented", c.str("ik_type")?);
        }
        if c.str("reference_axis")? != "BONE" {
            bail!("IK reference_axis {} is not implemented", c.str("reference_axis")?);
        }
        let pole = match c.id("pole_target")? {
            Some(p) => self.target(Some(&p.name), c.str("pole_subtarget")?, 0.0, what)?,
            None => None,
        };
        Ok(Some(IkCon {
            label: what.to_string(),
            owner,
            chain_count: c.i64("chain_count")?.max(0) as u32,
            use_tail: c.bool("use_tail")?,
            iterations: c.i64("iterations")?.max(0) as u32,
            target,
            pole,
            pole_angle: c.f64("pole_angle")?,
            weight: c.f64("weight")?,
            orient_weight: c.f64("orient_weight")?,
            use_location: c.bool("use_location")?,
            use_rotation: c.bool("use_rotation")?,
            use_stretch: c.bool("use_stretch")?,
            influence: inf,
        }))
    }
}

/// Whether Blender skips a constraint whatever its settings: muted, a stored influence of 0, or invalid.
fn skipped(c: &Constraint, inf: Inf) -> bool {
    c.mute || (inf.slot().is_none() && inf.value <= 0.0) || invalid(c)
}

/// Flagged invalid (`is_valid` false): Blender neither evaluates it nor makes a dependency of its targets (an IK whose
/// pole is the armature itself without a bone is one).
fn invalid(c: &Constraint) -> bool {
    c.props.0.get("is_valid").and_then(|v| v.as_bool()) == Some(false)
}

/// Per scene object: disabled in viewports through its collections: none of its collections is
/// enabled (an enabled collection: reachable from the scene's collection through collections neither disabled in
/// viewports nor excluded from the view layer). The first view layer's exclusions are taken; other view layers that
/// exclude otherwise are an `Unsupported`.
fn disabled_objects(scene: &Scene, cx: &mut Ctx) -> Vec<bool> {
    let layers = &scene.view_layers;
    let excluded = |name: &str, layer: usize| layers.get(layer).and_then(|v| v.layer_collections.get(name)).is_some_and(|l| l.exclude);
    if layers.len() > 1 {
        for c in &scene.collections {
            if (1..layers.len()).any(|l| excluded(&c.name, l) != excluded(&c.name, 0)) {
                cx.unsupported(format!("collection '{}'", c.name), "excluded in one view layer and not in another (the first view layer's is taken)");
            }
        }
    }
    let by_name: HashMap<&str, &scene::Collection> = scene.collections.iter().map(|c| (c.name.as_str(), &**c)).collect();
    let mut enabled: std::collections::HashSet<&str> = std::collections::HashSet::new();
    if let Some(master) = scene.collections.first().map(|c| &**c) {
        let mut stack = vec![master];
        enabled.insert(master.name.as_str());
        while let Some(c) = stack.pop() {
            for child in &c.children {
                if let Some(&k) = by_name.get(child.as_str()) {
                    if !k.hide_viewport && !excluded(&k.name, 0) && enabled.insert(k.name.as_str()) {
                        stack.push(k);
                    }
                }
            }
        }
    }
    scene.objects.iter().map(|o| !o.collections.iter().any(|c| enabled.contains(c.as_str()))).collect()
}

fn object_owner(name: &str) -> scene::Owner {
    scene::Owner { collection: "objects".into(), name: name.into(), embedded: None }
}

/// The armatures of the layout: the scene's armature objects, in `Scene::objects` order.
pub(super) fn layout_armatures(scene: &Scene) -> Vec<usize> {
    (0..scene.objects.len()).filter(|&i| scene.objects[i].in_scene && scene.objects[i].kind == "ARMATURE").collect()
}

/// An object's channels in the order of `ObjectNode::ch`.
pub(super) fn object_channels(ob: &scene::Object) -> [(&'static str, &[f64]); 9] {
    [
        ("location", &ob.location),
        ("rotation_euler", &ob.rotation_euler),
        ("rotation_quaternion", &ob.rotation_quaternion),
        ("rotation_axis_angle", &ob.rotation_axis_angle),
        ("scale", &ob.scale),
        ("delta_location", &ob.delta_location),
        ("delta_rotation_euler", &ob.delta_rotation_euler),
        ("delta_rotation_quaternion", &ob.delta_rotation_quaternion),
        ("delta_scale", &ob.delta_scale),
    ]
}

/// Names to indices, for the nodes' targets.
fn ctx<'s>(scene: &'s Scene, anim: &'s Animation<'s>, armatures: &[usize]) -> Result<Ctx<'s>> {
    let object_index: HashMap<&str, usize> = scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect();
    let arm_of: HashMap<usize, usize> = armatures.iter().enumerate().map(|(a, &o)| (o, a)).collect();
    let mut datas = Vec::new();
    for &o in armatures {
        let ob = &scene.objects[o];
        let data = ob.data.as_deref().ok_or_else(|| anyhow!("armature object '{}' has no data", ob.name))?;
        let d = scene.armatures.iter().position(|a| a.name == data).ok_or_else(|| anyhow!("no armature data '{data}'"))?;
        let pose = ob.pose.as_ref().ok_or_else(|| anyhow!("armature object '{}' has no pose", ob.name))?;
        let arm = &scene.armatures[d];
        if pose.bones.len() != arm.bones.len() || pose.bones.iter().zip(&arm.bones).any(|(p, b)| p.name != b.name) {
            bail!("armature object '{}': its pose bones are not its data's bones in order", ob.name);
        }
        datas.push(d);
    }
    let bone_index = vec![std::cell::OnceCell::new(); datas.len()];
    Ok(Ctx { scene, anim, object_index, arm_of, datas, bone_index, unsupported: Vec::new(), consumed: Default::default() })
}

pub(super) fn build(scene: &Scene, anim: &Animation, armatures: &[usize]) -> Result<Built> {
    let mut cx = ctx(scene, anim, armatures)?;
    let datas = cx.datas.clone();

    // Armatures and their bones.
    let mut arms = Vec::with_capacity(armatures.len());
    for (a, &o) in armatures.iter().enumerate() {
        arms.push(arm_node(&mut cx, scene, a, o, datas[a], None)?);
    }

    // Objects.
    let mut objects = Vec::with_capacity(scene.objects.len());
    for (o, ob) in scene.objects.iter().enumerate() {
        objects.push(object_node(&mut cx, scene, o, ob)?);
    }
    let pre_live: Vec<bool> = objects.iter().map(|n| n.live).collect();
    let outside = flags(scene, &mut cx, anim, &mut objects, &arms);
    animated_settings(scene, &mut cx, anim, 0, &|_| false);
    Ok(Built { objects, arms, unsupported: cx.unsupported, outside, pre_live })
}

/// An armature's node (`a` in the layout, object `o`, data `d` in `Scene::armatures`): its bones and IK constraints.
/// `reuse`: an earlier node of it and its bones whose pose bone changed since (the others' nodes and IKs are taken
/// from it: a bone's node reads its data bone and pose bone, the store's slots of its paths, and of its targets
/// their indices and rotation modes only).
fn arm_node(cx: &mut Ctx, scene: &Scene, a: usize, o: usize, d: usize, reuse: Option<(&Arm, &[bool])>) -> Result<Arm> {
        let ob = &scene.objects[o];
        let data = &scene.armatures[d];
        let pose = ob.pose.as_ref().unwrap();
        let owner = object_owner(&ob.name);
        let mut bones = Vec::with_capacity(data.bones.len());
        let mut iks = Vec::new();
        for (b, (db, pb)) in data.bones.iter().zip(&pose.bones).enumerate() {
            if let Some((was, changed)) = reuse {
                if !changed[b] {
                    bones.push(was.bones[b].clone());
                    iks.extend(was.iks.iter().filter(|k| k.owner == b).cloned());
                    continue;
                }
            }
            let parent = match &db.parent {
                None => None,
                Some(p) => Some(*cx.bones(a).get(p.as_str()).ok_or_else(|| anyhow!("bone '{}': no parent '{p}'", db.name))?),
            };
            if parent.is_some_and(|p| p >= b) {
                bail!("armature '{}': bone '{}' comes before its parent", data.name, db.name);
            }
            let rest = BoneRest {
                matrix_local: mat4_rows(&db.matrix_local),
                length: db.length,
                inherit_rotation: db.use_inherit_rotation,
                inherit_scale: InheritScale::from_name(&db.inherit_scale)?,
                local_location: db.use_local_location,
                connected: db.use_connect,
            };
            let base = format!("pose.bones[{}]", quote(&pb.name));
            let path = |p: &str| format!("{base}.{p}");
            let rotation = match pb.rotation_mode.as_str() {
                "QUATERNION" => RotSrc::Quaternion(cx.srcs(&owner, &path("rotation_quaternion"), pb.rotation_quaternion)),
                "AXIS_ANGLE" => RotSrc::AxisAngle(cx.srcs(&owner, &path("rotation_axis_angle"), pb.rotation_axis_angle)),
                m => RotSrc::Euler(cx.srcs(&owner, &path("rotation_euler"), pb.rotation_euler), EulerOrder::from_blender(m)?),
            };
            let location = cx.srcs(&owner, &path("location"), pb.location);
            let scale = cx.srcs(&owner, &path("scale"), pb.scale);
            if cx.anim.slot(&owner, &path("rotation_mode"), 0).is_some() {
                cx.unsupported(format!("bone '{}' of '{}'", pb.name, ob.name), "an animated rotation_mode (its saved mode is used)");
            }
            let mut constraints = Vec::new();
            let mut has_ik = false;
            for c in &pb.constraints {
                let what = format!("constraint '{}' ({}) of bone '{}' of '{}'", c.name, c.kind, pb.name, ob.name);
                let inf = cx.influence(&owner, &format!("{base}."), c);
                if c.kind == "IK" {
                    if has_ik {
                        continue;
                    }
                    match cx.ik(c, b, inf, &what) {
                        Ok(Some(ik)) => {
                            has_ik = true;
                            iks.push(ik);
                        }
                        Ok(None) => {}
                        Err(e) => cx.unsupported(what, e.to_string()),
                    }
                    continue;
                }
                match cx.constraint(c, &owner, &format!("{base}."), &pb.rotation_mode, inf, &what) {
                    Ok(Some(con)) => constraints.push(con),
                    Ok(None) => {}
                    Err(e) => cx.unsupported(what, e.to_string()),
                }
            }
            bones.push(BoneNode {
                parent,
                rest32: BoneRest32::new(&rest, &db.matrix, db.head),
                rest,
                use_relative_parent: db.use_relative_parent,
                location,
                rotation,
                scale,
                constraints,
                has_constraints: !pb.constraints.is_empty(),
            });
        }
        Ok(Arm { object: o, rest_position: data.pose_position == "REST", bones: std::sync::Arc::new(bones), iks })
}

/// An object's node, before the depsgraph's membership ([`flags`]).
fn object_node(cx: &mut Ctx, scene: &Scene, o: usize, ob: &scene::Object) -> Result<ObjectNode> {
        let owner = object_owner(&ob.name);
        let saved = mat4_rows(&ob.matrix_world);
        let mut node = ObjectNode {
            live: ob.in_scene,
            saved,
            mode: RotationMode::from_blender(&ob.rotation_mode)?,
            ch: [Src { slot: Src::STORED, value: 0.0 }; 30],
            parent: None,
            parent_inverse: mat4_rows(&ob.matrix_parent_inverse),
            constraints: Vec::new(),
            arm: cx.arm_of.get(&o).copied(),
            hide: None,
        };
        let what = format!("object '{}'", ob.name);
        let channels = object_channels(ob);
        let mut k = 0;
        for (path, values) in channels {
            for (i, &v) in values.iter().enumerate() {
                node.ch[k] = cx.src(&owner, path, i, v);
                k += 1;
            }
        }
        if !ob.in_scene {
            // Not evaluated; its channels are a driver's to read.
            return Ok(node);
        }
        if cx.anim.slot(&owner, "rotation_mode", 0).is_some() {
            cx.unsupported(what.clone(), "an animated rotation_mode (its saved mode is used)");
        }
        if let Some(p) = &ob.parent {
            let &pi = cx.object_index.get(p.as_str()).ok_or_else(|| anyhow!("{what}: no parent object '{p}'"))?;
            let po = &scene.objects[pi];
            let curve_path = matches!(po.kind.as_str(), "CURVE")
                && po.data.as_deref().and_then(|d| scene.curve(d).ok()).is_some_and(|c| c.props.0.get("use_path").and_then(|v| v.as_bool()) == Some(true));
            match ParentKind::from_blender(&ob.parent_type, curve_path) {
                Ok(ParentKind::Object) => node.parent = Some(ObjParent::Object(pi)),
                Ok(ParentKind::Bone) => {
                    let &arm = cx.arm_of.get(&pi).ok_or_else(|| anyhow!("{what}: bone parent '{p}' is not an armature of the scene"))?;
                    match cx.bones(arm).get(ob.parent_bone.as_str()) {
                        Some(&bone) => node.parent = Some(ObjParent::Bone { object: pi, arm, bone }),
                        // Blender then parents to the armature object.
                        None => node.parent = Some(ObjParent::Object(pi)),
                    }
                }
                Err(e) => {
                    cx.unsupported(what.clone(), format!("{e} (its saved matrix_world holds)"));
                    node.live = false;
                }
            }
        }
        for c in &ob.constraints {
            let cwhat = format!("constraint '{}' ({}) of object '{}'", c.name, c.kind, ob.name);
            let inf = cx.influence(&owner, "", c);
            if c.kind == "IK" {
                if !c.mute {
                    cx.unsupported(cwhat, "an IK constraint on an object is not implemented");
                }
                continue;
            }
            match cx.constraint(c, &owner, "", &ob.rotation_mode, inf, &cwhat) {
                Ok(Some(con)) => node.constraints.push(con),
                Ok(None) => {}
                Err(e) => cx.unsupported(cwhat, e.to_string()),
            }
        }
        if ob.props.0.get("rigid_body").is_some_and(|v| !v.is_null()) {
            cx.unsupported(what.clone(), "a rigid body (its simulated matrix is not computed)");
        }
        Ok(node)
}

/// Which objects the depsgraph leaves out (their nodes then not live) or decides per frame (`hide`); per object,
/// whether it is in the scene but outside.
fn flags(scene: &Scene, cx: &mut Ctx, anim: &Animation, objects: &mut [ObjectNode], arms: &[Arm]) -> Vec<bool> {

    // Measured (`tests/blender/eval_cases.py`, hidden_and_excluded): an object disabled in viewports (its own
    // `hide_viewport`), or whose every collection is disabled in viewports (`Collection.hide_viewport`) or excluded
    // from the view layer (or under one that is), is not in the depsgraph: its saved matrix holds -- unless an
    // evaluated object needs it (as its parent, a constraint's or a driver's target), when Blender evaluates it
    // whole. Hidden in the view layer (the eye) and hidden from renders change nothing.
    let by_collection = disabled_objects(scene, cx);
    let disabled: Vec<bool> = scene.objects.iter().zip(&by_collection).map(|(o, &c)| o.hide_viewport || c).collect();
    // Measured: an object whose `hide_viewport` is keyed is evaluated on the frames where the key is false and not on
    // those where it is true (held true throughout: never). Unless something needs it, it is decided per frame.
    let keyed_hide: Vec<Option<Src>> = scene
        .objects
        .iter()
        .map(|ob| {
            let owner = object_owner(&ob.name);
            cx.anim.slot(&owner, "hide_viewport", 0).map(|_| cx.src(&owner, "hide_viewport", 0, ob.hide_viewport as u8 as f64))
        })
        .collect();
    let mut needed = vec![false; objects.len()];
    for (o, d) in disabled.iter().enumerate() {
        needed[o] = !d && keyed_hide[o].is_none();
    }
    // Drivers on datablocks other than objects (shape keys, materials): their targets are needed.
    let mut driver_targets: Vec<Vec<usize>> = vec![Vec::new(); objects.len()];
    for td in anim.transform_drivers() {
        let owner = &scene.anim[anim.slots()[td.slot].owner].owner;
        let targets = td.targets.iter().map(|t| t.object);
        match cx.object_index.get(owner.name.as_str()) {
            Some(&o) if owner.collection == "objects" && owner.embedded.is_none() => driver_targets[o].extend(targets),
            _ => targets.for_each(|t| needed[t] = true),
        }
    }
    let arm_index: HashMap<usize, usize> = arms.iter().enumerate().map(|(a, arm)| (arm.object, a)).collect();
    loop {
        let mut changed = false;
        for o in 0..objects.len() {
            if !(objects[o].live && needed[o]) {
                continue;
            }
            let mut deps: Vec<usize> = objects[o].constraints.iter().filter_map(|c| match c.target {
                Some(Target::Object(t)) => Some(t),
                Some(Target::Bone { arm, .. }) => Some(arms[arm].object),
                None => None,
            }).collect();
            match objects[o].parent {
                Some(ObjParent::Object(p)) => deps.push(p),
                Some(ObjParent::Bone { object, .. }) => deps.push(object),
                None => {}
            }
            deps.extend_from_slice(&driver_targets[o]);
            if let Some(&a) = arm_index.get(&o) {
                let arm = &arms[a];
                let ts = arm.bones.iter().flat_map(|b| b.constraints.iter().filter_map(|c| c.target.as_ref()));
                let iks = arm.iks.iter().flat_map(|ik| std::iter::once(&ik.target).chain(&ik.pole));
                deps.extend(ts.chain(iks).map(|t| match *t {
                    Target::Object(t) => t,
                    Target::Bone { arm, .. } => arms[arm].object,
                }));
            }
            for d in deps {
                if !needed[d] {
                    needed[d] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut outside = vec![false; objects.len()];
    for (o, node) in objects.iter_mut().enumerate() {
        if needed[o] {
            continue;
        }
        match keyed_hide[o] {
            Some(h) if !by_collection[o] && node.live => node.hide = Some(h),
            _ => {
                outside[o] = node.live;
                node.live = false;
            }
        }
    }
    outside
}

/// Animated constraint settings other than the influence: not read per frame (the slots from `from` on, and those
/// `pick` takes).
fn animated_settings(scene: &Scene, cx: &mut Ctx, anim: &Animation, from: usize, pick: &dyn Fn(&crate::anim::Slot) -> bool) {
    for (s, slot) in anim.slots().iter().enumerate() {
        if s < from && !pick(slot) {
            continue;
        }
        let owner = &scene.anim[slot.owner].owner;
        if owner.collection != "objects" || owner.embedded.is_some() {
            continue;
        }
        let consumed = cx.consumed.borrow().iter().any(|(o, p)| *o == owner.name && *p == slot.path);
        if slot.path.contains("constraints[") && !slot.path.ends_with(".influence") && !consumed {
            cx.unsupported(
                format!("object '{}' property '{}[{}]'", owner.name, slot.path, slot.index),
                "an animated constraint setting (its saved value is used)",
            );
        }
    }
}

/// The bone a `pose.bones["name"]...` path names.
fn bone_of_path(path: &str) -> Option<String> {
    let rest = path.strip_prefix("pose.bones[\"")?;
    let mut name = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => name.push(chars.next()?),
            '"' => return Some(name),
            _ => name.push(c),
        }
    }
    None
}

/// The object nodes of a version of a scene that appends objects to the version `old` was built for and may change
/// some of its objects' records (`anim` the new version's store, `from_slot` its first slot the old store did not
/// have, `owners` the animation data of the changed objects): the old nodes as they were before the depsgraph's
/// membership (`pre_live`), the nodes of the new objects and of the objects `objects_of` built again, the armatures
/// `arms_of` (layout indices, with their bones whose pose bone changed) built again in `arms` (the other bones'
/// nodes kept when no slot is new), the membership decided again over all. `None` when that changes
/// the membership (evaluated, decided per frame, outside: `outside`) of an old object other than a rebuilt one that
/// is not an armature, or anything is noted: the caller then builds whole.
#[allow(clippy::too_many_arguments)]
pub(super) fn extend(
    scene: &Scene,
    anim: &Animation,
    armatures: &[usize],
    arms: &mut std::sync::Arc<Vec<Arm>>,
    arms_of: &[(usize, Vec<bool>)],
    old: &[ObjectNode],
    pre_live: &[bool],
    outside: &[bool],
    from_slot: usize,
    objects_of: &[usize],
    owners: &[usize],
) -> Result<Option<Built>> {
    let mut cx = ctx(scene, anim, armatures)?;
    // Per rebuilt armature (its object's name): the bones built again, whose animated settings are looked at again.
    let mut rebuilt_bones: HashMap<&str, std::collections::HashSet<&str>> = HashMap::new();
    if !arms_of.is_empty() {
        let new = std::sync::Arc::make_mut(arms);
        for (a, changed) in arms_of {
            let (a, d) = (*a, cx.datas[*a]);
            let ob = &scene.objects[armatures[a]];
            // The bones with a new slot are built again as well.
            let owner = object_owner(&ob.name);
            let grown: std::collections::HashSet<String> =
                anim.slots()[from_slot..].iter().filter(|s| scene.anim[s.owner].owner == owner).filter_map(|s| bone_of_path(&s.path)).collect();
            let bones = &ob.pose.as_ref().unwrap().bones;
            let changed: Vec<bool> = bones.iter().zip(changed).map(|(pb, &c)| c || grown.contains(&pb.name)).collect();
            let was = new[a].clone();
            new[a] = arm_node(&mut cx, scene, a, armatures[a], d, Some((&was, changed.as_slice())))?;
            rebuilt_bones.insert(&ob.name, bones.iter().zip(&changed).filter(|(_, c)| **c).map(|(pb, _)| pb.name.as_str()).collect());
        }
    }
    let n = old.len();
    let mut objects: Vec<ObjectNode> = old.iter().zip(pre_live).map(|(x, &live)| ObjectNode { live, hide: None, ..x.clone() }).collect();
    for &o in objects_of {
        objects[o] = object_node(&mut cx, scene, o, &scene.objects[o])?;
    }
    for o in n..scene.objects.len() {
        objects.push(object_node(&mut cx, scene, o, &scene.objects[o])?);
    }
    let pre: Vec<bool> = objects.iter().map(|x| x.live).collect();
    let now = flags(scene, &mut cx, anim, &mut objects, arms);
    // The rebuilt objects' slots: their own, and their rebuilt bones' (the others' read what they read before).
    let pick = |slot: &crate::anim::Slot| {
        owners.contains(&slot.owner)
            && match bone_of_path(&slot.path) {
                None => true,
                Some(b) => rebuilt_bones.get(scene.anim[slot.owner].owner.name.as_str()).is_some_and(|s| s.contains(b.as_str())),
            }
    };
    animated_settings(scene, &mut cx, anim, from_slot, &pick);
    let free = |o: usize| objects_of.contains(&o) && !armatures.contains(&o);
    if !cx.unsupported.is_empty() || (0..n).any(|o| !free(o) && (objects[o].live != old[o].live || objects[o].hide != old[o].hide || now[o] != outside[o])) {
        return Ok(None);
    }
    Ok(Some(Built { objects, arms: Vec::new(), unsupported: Vec::new(), outside: now, pre_live: pre }))
}
