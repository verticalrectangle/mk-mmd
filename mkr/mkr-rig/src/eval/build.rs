//! What the evaluator resolves once, in `Evaluator::new`: every object's and pose bone's channels as slots or stored
//! values, parents, constraint stacks with their settings parsed and their targets as indices, IK constraints.

use std::collections::HashMap;

use anyhow::{Result, anyhow, bail};

use crate::anim::Animation;
use crate::bone::{self, BoneRest, InheritScale};
use crate::con_copy::{self, CopyLocation, CopyRotation, CopyTransforms, Transformation};
use crate::con_track::{self, LimitRotation, LockAxis, TrackAxis, UpAxis};
use crate::conspace::Space;
use crate::frame::{Frame, Influence, Unsupported};
use crate::math::{DMat4, mat4_rows};
use crate::object::{ParentKind, RotationMode};
use crate::scene::{self, Constraint, Generic, Scene};
use crate::values::quote;

/// A scalar input: an animated slot, or the value the scene stores.
#[derive(Clone, Copy, Debug)]
pub(super) struct Src {
    slot: u32,
    value: f64,
}

impl Src {
    const STORED: u32 = u32::MAX;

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
#[derive(Clone, Copy, Debug)]
pub(super) enum Target {
    Object(usize),
    /// `arm` indexes `Evaluator::arms` (`Layout::armatures`).
    Bone { arm: usize, bone: usize, head_tail: f64 },
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ConKind {
    CopyTransforms(CopyTransforms),
    CopyRotation(CopyRotation, con_copy::EulerOrder),
    CopyLocation(CopyLocation),
    Transformation(Transformation, con_copy::EulerOrder),
    LimitRotation(LimitRotation, con_track::EulerOrder),
    DampedTrack(TrackAxis),
    LockedTrack(TrackAxis, LockAxis),
    TrackTo(TrackAxis, UpAxis, bool),
}

impl ConKind {
    /// The aiming constraints read a bone target through `con_track::bone_target_matrix`, the copying ones through
    /// `con_copy::bone_target_at`.
    pub fn tracks(&self) -> bool {
        matches!(self, ConKind::DampedTrack(..) | ConKind::LockedTrack(..) | ConKind::TrackTo(..))
    }
}

/// A constraint of a stack, ready to run.
#[derive(Clone, Debug)]
pub(super) struct Con {
    pub kind: ConKind,
    pub influence: Inf,
    pub owner_space: Space,
    pub target_space: Space,
    pub target: Option<Target>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum ObjParent {
    Object(usize),
    /// The armature object, its index in `arms`, the bone.
    Bone { object: usize, arm: usize, bone: usize },
}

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
}

#[derive(Clone, Copy, Debug)]
pub(super) enum RotSrc {
    Quaternion([Src; 4]),
    Euler([Src; 3], bone::EulerOrder),
    AxisAngle([Src; 4]),
}

pub(super) struct BoneNode {
    pub parent: Option<usize>,
    pub rest: BoneRest,
    pub use_relative_parent: bool,
    pub location: [Src; 3],
    pub rotation: RotSrc,
    pub scale: [Src; 3],
    pub constraints: Vec<Con>,
    /// The bone has constraints (IK included): Blender then puts a connected bone's head back after them.
    pub has_constraints: bool,
}

/// An IK constraint (the first active one of a bone's stack).
#[derive(Clone, Debug)]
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

pub(super) struct Arm {
    /// Index into `Scene::objects`.
    pub object: usize,
    /// `pose_position` `REST`: every bone at its rest, no constraints, no IK.
    pub rest_position: bool,
    pub bones: Vec<BoneNode>,
    pub iks: Vec<IkCon>,
}

/// What `build` gives.
pub(super) struct Built {
    pub objects: Vec<ObjectNode>,
    pub arms: Vec<Arm>,
    pub unsupported: Vec<Unsupported>,
}

struct Ctx<'s> {
    scene: &'s Scene,
    anim: &'s Animation<'s>,
    object_index: HashMap<&'s str, usize>,
    /// Scene object index to `arms` index.
    arm_of: HashMap<usize, usize>,
    /// Per arm, its index in `Scene::armatures`.
    datas: Vec<usize>,
    /// Per arm, bone name to index.
    bone_index: Vec<HashMap<&'s str, usize>>,
    influences: HashMap<Influence, usize>,
    unsupported: Vec<Unsupported>,
}

impl Ctx<'_> {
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
        let &bone = self.bone_index[arm]
            .get(subtarget)
            .ok_or_else(|| anyhow!("{what}: armature '{name}' has no bone '{subtarget}'"))?;
        Ok(Some(Target::Bone { arm, bone, head_tail }))
    }

    /// A constraint's influence source (`prefix`: `pose.bones["b"].` for a bone's constraint, else empty).
    fn influence(&self, owner: &scene::Owner, prefix: &str, c: &Constraint) -> Inf {
        self.src(owner, &format!("{prefix}constraints[{}].influence", quote(&c.name)), 0, c.influence)
    }

    /// One non-IK constraint parsed; `Ok(None)` for one Blender skips (muted, no influence, invalid, no target), an
    /// `Err` for a setting no module implements (the caller makes it an `Unsupported`).
    fn constraint(&self, c: &Constraint, owner_mode: &str, inf: Inf, what: &str) -> Result<Option<Con>> {
        if skipped(c, inf) {
            return Ok(None);
        }
        let owner_space = Space::from_name(c.str("owner_space")?)?;
        let target_space = Space::from_name(c.str("target_space")?)?;
        let order_copy = || con_copy::EulerOrder::of_rotation_mode(owner_mode);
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
                    euler_order: con_copy::EulerOrder::setting(c.str("euler_order")?)?,
                },
                order_copy()?,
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
                        to_euler_order: con_copy::EulerOrder::setting(c.str("to_euler_order")?)?,
                        mix_mode: con_copy::LocationMix::from_name(c.str("mix_mode")?)?,
                        mix_mode_rot: con_copy::TransformRotationMix::from_name(c.str("mix_mode_rot")?)?,
                        mix_mode_scale: con_copy::ScaleMix::from_name(c.str("mix_mode_scale")?)?,
                        use_motion_extrapolate: c.bool("use_motion_extrapolate")?,
                    },
                    order_copy()?,
                )
            }
            "LIMIT_ROTATION" => ConKind::LimitRotation(
                LimitRotation {
                    use_limit: flags("use_limit_")?,
                    min: [c.f64("min_x")?, c.f64("min_y")?, c.f64("min_z")?],
                    max: [c.f64("max_x")?, c.f64("max_y")?, c.f64("max_z")?],
                    euler_order: LimitRotation::euler_order_from_blender(c.str("euler_order")?)?,
                    use_legacy_behavior: c.bool("use_legacy_behavior")?,
                },
                con_track::EulerOrder::of_rotation_mode(owner_mode)?,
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
            other => bail!("constraint type {other} is not implemented"),
        };
        let target = if matches!(kind, ConKind::LimitRotation(..)) {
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
        if skipped(c, inf) {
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

/// Whether Blender skips a constraint whatever its settings: muted, a stored influence of 0, or flagged invalid
/// (`is_valid` false: Blender neither evaluates it nor makes a dependency of its targets; an IK whose pole is the
/// armature itself without a bone is one).
fn skipped(c: &Constraint, inf: Inf) -> bool {
    c.mute || matches!(inf, Inf::Stored(v) if v <= 0.0) || c.props.0.get("is_valid").and_then(|v| v.as_bool()) == Some(false)
}

fn object_owner(name: &str) -> scene::Owner {
    scene::Owner { collection: "objects".into(), name: name.into(), embedded: None }
}

/// The armatures of the layout: the scene's armature objects, in `Scene::objects` order.
pub(super) fn layout_armatures(scene: &Scene) -> Vec<usize> {
    (0..scene.objects.len()).filter(|&i| scene.objects[i].in_scene && scene.objects[i].kind == "ARMATURE").collect()
}

pub(super) fn build(scene: &Scene, anim: &Animation, influences: &[Influence], armatures: &[usize]) -> Result<Built> {
    let object_index: HashMap<&str, usize> = scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect();
    let arm_of: HashMap<usize, usize> = armatures.iter().enumerate().map(|(a, &o)| (o, a)).collect();
    let mut datas = Vec::new();
    let mut bone_index = Vec::new();
    for &o in armatures {
        let ob = &scene.objects[o];
        let data = ob.data.as_deref().ok_or_else(|| anyhow!("armature object '{}' has no data", ob.name))?;
        let d = scene.armatures.iter().position(|a| a.name == data).ok_or_else(|| anyhow!("no armature data '{data}'"))?;
        let pose = ob.pose.as_ref().ok_or_else(|| anyhow!("armature object '{}' has no pose", ob.name))?;
        let arm = &scene.armatures[d];
        if pose.bones.len() != arm.bones.len() || pose.bones.iter().zip(&arm.bones).any(|(p, b)| p.name != b.name) {
            bail!("armature object '{}': its pose bones are not its data's bones in order", ob.name);
        }
        bone_index.push(arm.bones.iter().enumerate().map(|(i, b)| (b.name.as_str(), i)).collect::<HashMap<_, _>>());
        datas.push(d);
    }
    let mut cx = Ctx {
        scene,
        anim,
        object_index,
        arm_of,
        datas: datas.clone(),
        bone_index,
        influences: influences.iter().enumerate().map(|(i, k)| (k.clone(), i)).collect(),
        unsupported: Vec::new(),
    };

    // Armatures and their bones.
    let mut arms = Vec::new();
    for (a, &o) in armatures.iter().enumerate() {
        let ob = &scene.objects[o];
        let data = &scene.armatures[datas[a]];
        let pose = ob.pose.as_ref().unwrap();
        let owner = object_owner(&ob.name);
        let mut bones = Vec::with_capacity(data.bones.len());
        let mut iks = Vec::new();
        for (b, (db, pb)) in data.bones.iter().zip(&pose.bones).enumerate() {
            let parent = match &db.parent {
                None => None,
                Some(p) => Some(*cx.bone_index[a].get(p.as_str()).ok_or_else(|| anyhow!("bone '{}': no parent '{p}'", db.name))?),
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
                m => RotSrc::Euler(cx.srcs(&owner, &path("rotation_euler"), pb.rotation_euler), bone::EulerOrder::from_name(m)?),
            };
            let location = cx.srcs(&owner, &path("location"), pb.location);
            let scale = cx.srcs(&owner, &path("scale"), pb.scale);
            if cx.anim.slot(&owner, &path("rotation_mode"), 0).is_some() {
                cx.unsupported(format!("bone '{}' of '{}'", pb.name, ob.name), "an animated rotation_mode (its saved mode is used)");
            }
            let mut constraints = Vec::new();
            let mut has_ik = false;
            for (ci, c) in pb.constraints.iter().enumerate() {
                let what = format!("constraint '{}' ({}) of bone '{}' of '{}'", c.name, c.kind, pb.name, ob.name);
                let inf = cx.influence(c, o, Some(b), ci);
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
                match cx.constraint(c, &pb.rotation_mode, inf, &what) {
                    Ok(Some(con)) => constraints.push(con),
                    Ok(None) => {}
                    Err(e) => cx.unsupported(what, e.to_string()),
                }
            }
            bones.push(BoneNode {
                parent,
                rest,
                use_relative_parent: db.use_relative_parent,
                location,
                rotation,
                scale,
                constraints,
                has_constraints: !pb.constraints.is_empty(),
            });
        }
        arms.push(Arm { object: o, rest_position: data.pose_position == "REST", bones, iks });
    }

    // Objects.
    let mut objects = Vec::with_capacity(scene.objects.len());
    for (o, ob) in scene.objects.iter().enumerate() {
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
        };
        if !ob.in_scene {
            objects.push(node);
            continue;
        }
        let what = format!("object '{}'", ob.name);
        let channels: [(&str, &[f64]); 9] = [
            ("location", &ob.location),
            ("rotation_euler", &ob.rotation_euler),
            ("rotation_quaternion", &ob.rotation_quaternion),
            ("rotation_axis_angle", &ob.rotation_axis_angle),
            ("scale", &ob.scale),
            ("delta_location", &ob.delta_location),
            ("delta_rotation_euler", &ob.delta_rotation_euler),
            ("delta_rotation_quaternion", &ob.delta_rotation_quaternion),
            ("delta_scale", &ob.delta_scale),
        ];
        let mut k = 0;
        for (path, values) in channels {
            for (i, &v) in values.iter().enumerate() {
                node.ch[k] = cx.src(&owner, path, i, v);
                k += 1;
            }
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
                    match cx.bone_index[arm].get(ob.parent_bone.as_str()) {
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
        for (ci, c) in ob.constraints.iter().enumerate() {
            let cwhat = format!("constraint '{}' ({}) of object '{}'", c.name, c.kind, ob.name);
            let inf = cx.influence(c, o, None, ci);
            if c.kind == "IK" {
                if !c.mute {
                    cx.unsupported(cwhat, "an IK constraint on an object is not implemented");
                }
                continue;
            }
            match cx.constraint(c, &ob.rotation_mode, inf, &cwhat) {
                Ok(Some(con)) => node.constraints.push(con),
                Ok(None) => {}
                Err(e) => cx.unsupported(cwhat, e.to_string()),
            }
        }
        if ob.props.0.get("rigid_body").is_some_and(|v| !v.is_null()) {
            cx.unsupported(what.clone(), "a rigid body (its simulated matrix is not computed)");
        }
        objects.push(node);
    }

    // An object disabled in viewports (`hide_viewport`) is not in the depsgraph: its saved matrix holds (measured on
    // the bench) -- unless an evaluated object or bone needs it (then Blender pulls it in: inferred, not measured).
    // Armature objects are always evaluated.
    let mut needed = vec![false; objects.len()];
    for arm in &arms {
        needed[arm.object] = true;
        for b in &arm.bones {
            for c in &b.constraints {
                if let Some(Target::Object(t)) = c.target {
                    needed[t] = true;
                }
            }
        }
        for ik in &arm.iks {
            for t in std::iter::once(&ik.target).chain(&ik.pole) {
                if let Target::Object(t) = *t {
                    needed[t] = true;
                }
            }
        }
    }
    loop {
        let mut changed = false;
        for o in 0..objects.len() {
            let live = objects[o].live && (!scene.objects[o].hide_viewport || needed[o]);
            if !live {
                continue;
            }
            let mut deps: Vec<usize> = objects[o].constraints.iter().filter_map(|c| match c.target {
                Some(Target::Object(t)) => Some(t),
                _ => None,
            }).collect();
            match objects[o].parent {
                Some(ObjParent::Object(p)) => deps.push(p),
                Some(ObjParent::Bone { object, .. }) => deps.push(object),
                None => {}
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
    for (o, node) in objects.iter_mut().enumerate() {
        if scene.objects[o].hide_viewport && !needed[o] {
            node.live = false;
        }
    }

    // Animated constraint settings other than the influence: not read per frame.
    for slot in anim.slots() {
        let owner = &scene.anim[slot.owner].owner;
        if owner.collection != "objects" || owner.embedded.is_some() {
            continue;
        }
        if slot.path.contains("constraints[") && !slot.path.ends_with(".influence") {
            cx.unsupported(
                format!("object '{}' property '{}[{}]'", owner.name, slot.path, slot.index),
                "an animated constraint setting (its saved value is used)",
            );
        }
    }
    Ok(Built { objects, arms, unsupported: cx.unsupported })
}
