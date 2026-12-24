//! The outputs of a frame that are not matrices: every object's `hide_render`, every shape key block's value, the
//! cameras' `truth::CAMERA_FIELDS`, the curves' control points (keyed, then hooked) and the animated constraint
//! influences, from the frame's slot values ([`crate::anim::Animation`]) and the scene's stored values where nothing
//! animates a property.
//!
//! Everything by name is resolved in [`Values::new`]: a frame is copies of the stored values and the slots written
//! over them, with no allocation (but a curve whose hooks move points: [`Values::hooks`]).
//!
//! What a slot holds is the property as Blender's setter stores it: a float clamped to its hard range and rounded to
//! `f32` (a shape key block to `[slider_min, slider_max]`, an influence to `[0, 1]`, a camera's `lens` to `>= 1`,
//! `clip_start` to `>= 1e-6`), a boolean 0 or 1. The clamp is the store's ([`crate::anim`]), not done again here.
//!
//! What the cases (`tests/blender/values_cases.py`) show of Blender:
//! - a muted shape key block still reports its curve's value (mute only takes it out of the mix); the reference block
//!   reports its own value, keyed or stored;
//! - a non-relative key datablock's blocks report their values as a relative one's (keyed or stored): `eval_time`
//!   does not change them;
//! - the evaluated camera's fields are its data's (animation data on the camera DATA, `bpy.data.cameras`);
//! - a curve's keyed points are `splines[s].points[p].co[0..4]` (`w` the NURBS weight) and `.weight` (the same `w`
//!   in Blender 4.2), `splines[s].bezier_points[p].co / handle_left / handle_right[0..3]`; the evaluated curve holds
//!   them before its hooks move them;
//! - the animated constraint influences are those the truth dump lists: per object (in `Scene::objects` order, not
//!   the scene's, which the scene file does not keep: match by name), its action's curves, its drivers, its NLA
//!   strips' actions' curves, the first of each path.
//!
//! `Unsupported` (left as saved, named): a non-relative shape key datablock (its blocks are mixed by `eval_time`,
//! which a `Frame` does not give); a camera whose `angle`, `angle_x` or `angle_y` is animated (it sets the lens); a
//! keyed point of a 2D curve or of a curve with a Bezier spline whose handles are not `FREE` (Blender recomputes);
//! a curve object's modifier other than a Hook (enabled in the viewport); a hook of the `CURVE` falloff, or moving the
//! points of such a curve. A hook without an object, disabled in the viewport, or naming no points moves nothing,
//! as in Blender. `Err`: a path or name that does not resolve in the scene.

use std::collections::HashMap;

use anyhow::{anyhow, ensure, Context, Result};

use crate::anim::Animation;
use crate::curve::{self, BezierPoint, Falloff, Hook, Spline};
use crate::frame::{Frame, Influence, Layout, Unsupported};
use crate::math::{DMat4, DVec3, DVec4};
use crate::scene::{self, Generic, Owner, Scene};

/// The camera fields of a `Frame` (`truth::CAMERA_FIELDS`).
pub const CAMERA_FIELDS: [&str; 6] = ["lens", "shift_x", "shift_y", "sensor_width", "clip_start", "clip_end"];

/// A property of a list that a slot sets.
#[derive(Debug, Clone, Copy)]
struct Set {
    at: usize,
    slot: usize,
}

#[derive(Debug, Clone)]
struct Key {
    stored: Vec<f64>,
    sets: Vec<Set>,
}

#[derive(Debug, Clone)]
struct Camera {
    stored: [f64; 6],
    sets: Vec<Set>,
}

/// A keyed coordinate: row `at` of the curve's points, component `axis`.
#[derive(Debug, Clone, Copy)]
struct Coord {
    row: usize,
    axis: usize,
    slot: usize,
}

#[derive(Debug, Clone)]
enum Target {
    Object(usize),
    /// The armature object and the pose bone's index in it.
    Bone(usize, usize),
}

#[derive(Debug, Clone)]
struct HookPlan {
    target: Target,
    hook: Hook,
}

#[derive(Debug, Clone)]
struct Curve {
    object: usize,
    stored: Vec<[f64; 4]>,
    coords: Vec<Coord>,
    /// The splines as stored (the shape the hooks are applied to).
    splines: Vec<Spline>,
    /// Hooks that name points.
    hooks: Vec<HookPlan>,
}

/// The non-matrix outputs of a scene's frames.
#[derive(Debug, Clone)]
pub struct Values {
    layout: Layout,
    hide_stored: Vec<bool>,
    hide_sets: Vec<Set>,
    keys: Vec<Key>,
    cameras: Vec<Camera>,
    curves: Vec<Curve>,
    /// Per influence: its slot, or the stored influence.
    influences: Vec<Result<usize, f64>>,
    unsupported: Vec<Unsupported>,
}

/// A name as an RNA path quotes it (`"` and `\` escaped).
pub fn quote(name: &str) -> String {
    let mut s = String::with_capacity(name.len() + 2);
    s.push('"');
    for c in name.chars() {
        if c == '"' || c == '\\' {
            s.push('\\');
        }
        s.push(c);
    }
    s.push('"');
    s
}

/// `["name"]` at the start of `s`: the unescaped name and the rest.
fn quoted(s: &str) -> Option<(String, &str)> {
    let s = s.strip_prefix("[\"")?;
    let mut name = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => name.push(chars.next()?.1),
            '"' => return Some((name, s[i + 1..].strip_prefix(']')?)),
            _ => name.push(c),
        }
    }
    None
}

/// `[n]` at the start of `s`: the number and the rest.
fn indexed(s: &str) -> Option<(usize, &str)> {
    let s = s.strip_prefix('[')?;
    let end = s.find(']')?;
    Some((s[..end].parse().ok()?, &s[end + 1..]))
}

/// A constraint influence path: the pose bone's name (None for an object constraint) and the constraint's.
pub fn influence_path(path: &str) -> Option<(Option<String>, String)> {
    let (bone, rest) = match path.strip_prefix("pose.bones") {
        Some(r) => {
            let (b, r) = quoted(r)?;
            (Some(b), r.strip_prefix('.')?)
        }
        None => (None, path),
    };
    let (con, rest) = quoted(rest.strip_prefix("constraints")?)?;
    (rest == ".influence").then_some((bone, con))
}

/// A curve point path: the spline, the point, the row field (0 left handle, 1 point, 2 right handle; poly and NURBS
/// points 1) for `bezier_points`, and the components the array index addresses (`weight`: `w`).
enum PointPath {
    Point { spline: usize, point: usize, w_only: bool },
    Bezier { spline: usize, point: usize, field: usize },
    /// A point property that is not a coordinate (`radius`, `tilt`, `weight_softbody`...).
    Other,
}

fn point_path(path: &str) -> Option<PointPath> {
    let (spline, rest) = indexed(path.strip_prefix("splines")?)?;
    let rest = rest.strip_prefix('.')?;
    if let Some(r) = rest.strip_prefix("points") {
        let (point, r) = indexed(r)?;
        return Some(match r {
            ".co" => PointPath::Point { spline, point, w_only: false },
            ".weight" => PointPath::Point { spline, point, w_only: true },
            _ => PointPath::Other,
        });
    }
    let (point, r) = indexed(rest.strip_prefix("bezier_points")?)?;
    let field = match r {
        ".handle_left" => 0,
        ".co" => 1,
        ".handle_right" => 2,
        _ => return Some(PointPath::Other),
    };
    Some(PointPath::Bezier { spline, point, field })
}

fn owner(collection: &str, name: &str) -> Owner {
    Owner { collection: collection.to_string(), name: name.to_string(), embedded: None }
}

impl Values {
    pub fn new(scene: &Scene, anim: &Animation) -> Result<Values> {
        let mut unsupported = Vec::new();
        let mut layout = Layout::default();
        let object_index: HashMap<&str, usize> =
            scene.objects.iter().enumerate().map(|(i, o)| (o.name.as_str(), i)).collect();

        // hide_render.
        let hide_stored = scene.objects.iter().map(|o| o.hide_render).collect();
        let mut hide_sets = Vec::new();
        for (i, o) in scene.objects.iter().enumerate() {
            if let Some(slot) = anim.slot(&owner("objects", &o.name), "hide_render", 0) {
                hide_sets.push(Set { at: i, slot });
            }
        }

        // Shape keys.
        let mut keys = Vec::with_capacity(scene.shape_keys.len());
        for k in &scene.shape_keys {
            let ow = owner("shape_keys", &k.name);
            let mut sets = Vec::new();
            for (i, b) in k.blocks.iter().enumerate() {
                if let Some(slot) = anim.slot(&ow, &format!("key_blocks[{}].value", quote(&b.name)), 0) {
                    sets.push(Set { at: i, slot });
                }
            }
            if !k.use_relative {
                unsupported.push(Unsupported {
                    what: format!("shape key '{}'", k.name),
                    why: "not relative: its blocks are mixed by eval_time, which the frame does not give".into(),
                });
            }
            keys.push(Key { stored: k.blocks.iter().map(|b| b.value).collect(), sets });
        }

        // Cameras: the camera objects, their data's fields.
        let mut cameras = Vec::new();
        for (i, o) in scene.objects.iter().enumerate().filter(|(_, o)| o.kind == "CAMERA") {
            cameras.push(Self::camera(scene, anim, o, &mut unsupported)?);
            layout.cameras.push(i);
        }

        // Curves.
        let mut curves = Vec::new();
        for (i, o) in scene.objects.iter().enumerate().filter(|(_, o)| o.kind == "CURVE") {
            let name = o.data.as_deref().ok_or_else(|| anyhow!("curve object '{}' has no data", o.name))?;
            let data = scene.curve(name)?;
            curves.push(Self::curve(scene, anim, &object_index, i, o, data, &mut unsupported)?);
            layout.curves.push(i);
        }

        // Influences, as the truth dump finds them.
        let mut influences = Vec::new();
        for (i, o) in scene.objects.iter().enumerate().filter(|(_, o)| o.in_scene) {
            let Some(ad) = scene.anim_of("objects", &o.name, None) else { continue };
            let mut curves: Vec<usize> = Vec::new();
            if let Some(a) = &ad.action {
                curves.extend(&scene.action(a)?.fcurves);
            }
            curves.extend(ad.drivers.iter().map(|d| d.fcurve));
            for t in &ad.nla_tracks {
                for s in &t.strips {
                    if let Some(a) = &s.action {
                        curves.extend(&scene.action(a)?.fcurves);
                    }
                }
            }
            let paths = curves.iter().map(|&c| scene.fcurves[c].data_path.as_str());
            let ow = owner("objects", &o.name);
            let mut seen: Vec<&str> = Vec::new();
            for p in paths {
                let Some((bone, con)) = influence_path(p) else { continue };
                if seen.contains(&p) {
                    continue;
                }
                seen.push(p);
                let (bone, stack) = match &bone {
                    Some(b) => {
                        let pose = o.pose.as_ref().ok_or_else(|| anyhow!("object '{}': '{p}' but no pose", o.name))?;
                        let bi = pose
                            .bones
                            .iter()
                            .position(|x| &x.name == b)
                            .ok_or_else(|| anyhow!("object '{}': '{p}' names no pose bone", o.name))?;
                        (Some(bi), &pose.bones[bi].constraints)
                    }
                    None => (None, &o.constraints),
                };
                let ci = stack
                    .iter()
                    .position(|c| c.name == con)
                    .ok_or_else(|| anyhow!("object '{}': '{p}' names no constraint", o.name))?;
                layout.influences.push(Influence { object: i, bone, constraint: ci });
                influences.push(anim.slot(&ow, p, 0).ok_or(stack[ci].influence));
            }
        }

        Ok(Values { layout, hide_stored, hide_sets, keys, cameras, curves, influences, unsupported })
    }

    /// These of `scene`, theirs with the objects from `from` on put at its end: cameras and empties without
    /// constraints; `anim` is theirs with new slots at its end alone.
    pub(crate) fn with_objects(&self, scene: &Scene, anim: &Animation, from: usize) -> Result<Values> {
        let mut v = self.clone();
        for (i, o) in scene.objects.iter().enumerate().skip(from) {
            v.hide_stored.push(o.hide_render);
            if let Some(slot) = anim.slot(&owner("objects", &o.name), "hide_render", 0) {
                v.hide_sets.push(Set { at: i, slot });
            }
            if o.kind == "CAMERA" {
                v.cameras.push(Self::camera(scene, anim, o, &mut v.unsupported)?);
                v.layout.cameras.push(i);
            }
        }
        Ok(v)
    }

    fn camera(scene: &Scene, anim: &Animation, o: &scene::Object, unsupported: &mut Vec<Unsupported>) -> Result<Camera> {
        let name = o.data.as_deref().ok_or_else(|| anyhow!("camera object '{}' has no data", o.name))?;
        let cam = scene.camera(name)?;
        let ow = owner("cameras", name);
        let mut stored = [0.0; 6];
        let mut sets = Vec::new();
        for (f, field) in CAMERA_FIELDS.iter().enumerate() {
            stored[f] = cam.f64(field)?;
            if let Some(slot) = anim.slot(&ow, field, 0) {
                sets.push(Set { at: f, slot });
            }
        }
        for p in ["angle", "angle_x", "angle_y"] {
            if anim.slot(&ow, p, 0).is_some() {
                unsupported.push(Unsupported {
                    what: format!("camera '{name}' (object '{}')", o.name),
                    why: format!("'{p}' is animated: the lens it sets is not computed"),
                });
            }
        }
        Ok(Camera { stored, sets })
    }

    fn curve(
        scene: &Scene,
        anim: &Animation,
        object_index: &HashMap<&str, usize>,
        object: usize,
        o: &scene::Object,
        data: &scene::CurveData,
        unsupported: &mut Vec<Unsupported>,
    ) -> Result<Curve> {
        let what = || format!("curve object '{}'", o.name);
        let mut stored = Vec::new();
        let mut splines = Vec::with_capacity(data.splines.len());
        // Per spline: its first row.
        let mut first = Vec::with_capacity(data.splines.len());
        let mut fixed_handles = false;
        for s in &data.splines {
            first.push(stored.len());
            if s.kind == "BEZIER" {
                let mut pts = Vec::with_capacity(s.bezier_points.len());
                for p in &s.bezier_points {
                    stored.push([p.handle_left[0], p.handle_left[1], p.handle_left[2], 1.0]);
                    stored.push([p.co[0], p.co[1], p.co[2], 1.0]);
                    stored.push([p.handle_right[0], p.handle_right[1], p.handle_right[2], 1.0]);
                    let free = p.handle_left_type == "FREE" && p.handle_right_type == "FREE";
                    fixed_handles |= !free;
                    pts.push(BezierPoint {
                        handle_left: DVec3::from_array(p.handle_left),
                        co: DVec3::from_array(p.co),
                        handle_right: DVec3::from_array(p.handle_right),
                        free_handles: free,
                    });
                }
                splines.push(Spline::Bezier(pts));
            } else {
                stored.extend(s.points.iter().map(|p| p.co));
                splines.push(Spline::Points(s.points.iter().map(|p| DVec4::from_array(p.co)).collect()));
            }
        }
        let three_d = data.str("dimensions")? == "3D";
        let movable = |unsupported: &mut Vec<Unsupported>, why: &str| -> bool {
            let reason = if !three_d {
                "a 2D curve"
            } else if fixed_handles {
                "a curve with a Bezier spline whose handles are not FREE"
            } else {
                return true;
            };
            unsupported.push(Unsupported { what: what(), why: format!("{why} of {reason}: left as saved") });
            false
        };

        // Keyed coordinates.
        let mut coords = Vec::new();
        for (slot, s) in anim.slots().iter().enumerate() {
            let ow = &scene.anim[s.owner].owner;
            if ow.collection != "curves" || ow.name != data.name || ow.embedded.is_some() {
                continue;
            }
            let Some(pp) = point_path(&s.path) else { continue };
            let (spline, row, axis) = match pp {
                PointPath::Other => continue,
                PointPath::Point { spline, point, w_only } => {
                    let sp = data.splines.get(spline).with_context(|| format!("{}: '{}'", what(), s.path))?;
                    ensure!(sp.kind != "BEZIER" && point < sp.points.len(), "{}: '{}' names no point", what(), s.path);
                    let axis = if w_only { 3 } else { s.index };
                    ensure!(axis < 4 && (!w_only || s.index == 0), "{}: '{}'[{}]", what(), s.path, s.index);
                    (spline, point, axis)
                }
                PointPath::Bezier { spline, point, field } => {
                    let sp = data.splines.get(spline).with_context(|| format!("{}: '{}'", what(), s.path))?;
                    ensure!(sp.kind == "BEZIER" && point < sp.bezier_points.len(), "{}: '{}' names no point", what(), s.path);
                    ensure!(s.index < 3, "{}: '{}'[{}]", what(), s.path, s.index);
                    (spline, 3 * point + field, s.index)
                }
            };
            coords.push(Coord { row: first[spline] + row, axis, slot });
        }
        if !coords.is_empty() && !movable(unsupported, "keyed points") {
            coords.clear();
        }

        // Hooks.
        let mut hooks = Vec::new();
        for m in &o.modifiers {
            if !m.bool("show_viewport")? {
                continue;
            }
            if m.kind != "HOOK" {
                unsupported.push(Unsupported {
                    what: format!("{}, {}", what(), m.label()),
                    why: "a curve's modifier other than a Hook is not applied to its points".into(),
                });
                continue;
            }
            let indices = m.i64s("vertex_indices")?;
            let Some(target) = m.id("object")? else { continue };
            if indices.is_empty() {
                continue;
            }
            let falloff = match Falloff::from_blender(m.str("falloff_type")?) {
                Ok(f) => f,
                Err(e) => {
                    unsupported.push(Unsupported { what: format!("{}, {}", what(), m.label()), why: e.to_string() });
                    continue;
                }
            };
            if !movable(unsupported, &format!("{} moving points", m.label())) {
                continue;
            }
            let to = *object_index.get(target.name.as_str()).ok_or_else(|| anyhow!("{}: no object '{}'", m.label(), target.name))?;
            let sub = m.str("subtarget")?;
            let tobj = &scene.objects[to];
            let target = if !sub.is_empty() && tobj.kind == "ARMATURE" {
                let pose = tobj.pose.as_ref().ok_or_else(|| anyhow!("{}: armature '{}' has no pose", m.label(), tobj.name))?;
                let bi = pose
                    .bones
                    .iter()
                    .position(|b| b.name == sub)
                    .ok_or_else(|| anyhow!("{}: no bone '{sub}' in '{}'", m.label(), tobj.name))?;
                Target::Bone(to, bi)
            } else {
                Target::Object(to)
            };
            let center = m.vec3("center")?;
            hooks.push(HookPlan {
                target,
                hook: Hook {
                    vertex_indices: indices
                        .iter()
                        .map(|&i| usize::try_from(i).map_err(|_| anyhow!("{}: vertex index {i}", m.label())))
                        .collect::<Result<_>>()?,
                    target: DMat4::IDENTITY,
                    matrix_inverse: m.mat4("matrix_inverse")?,
                    center,
                    strength: m.f64("strength")?,
                    falloff,
                    falloff_radius: m.f64("falloff_radius")?,
                    use_falloff_uniform: m.bool("use_falloff_uniform")?,
                },
            });
        }
        Ok(Curve { object, stored, coords, splines, hooks })
    }

    /// The layout's `cameras`, `curves` and `influences` (the evaluator adds `armatures`).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// A frame with `hide_render`, `shape_keys`, `cameras`, `curves` and `influences` sized.
    pub fn new_frame(&self) -> Frame {
        Frame {
            hide_render: self.hide_stored.clone(),
            shape_keys: self.keys.iter().map(|k| k.stored.clone()).collect(),
            cameras: self.cameras.iter().map(|c| c.stored).collect(),
            curves: self.curves.iter().map(|c| c.stored.clone()).collect(),
            influences: vec![0.0; self.influences.len()],
            ..Frame::default()
        }
    }

    /// Fills `hide_render`, `shape_keys`, `cameras`, `influences` and the curves' points as keyed (before hooks) from
    /// the frame's slot values.
    pub fn eval(&self, slots: &[f64], out: &mut Frame) -> Result<()> {
        out.hide_render.copy_from_slice(&self.hide_stored);
        for s in &self.hide_sets {
            out.hide_render[s.at] = slots[s.slot] != 0.0;
        }
        for (k, v) in self.keys.iter().zip(&mut out.shape_keys) {
            v.copy_from_slice(&k.stored);
            for s in &k.sets {
                v[s.at] = slots[s.slot];
            }
        }
        for (c, v) in self.cameras.iter().zip(&mut out.cameras) {
            *v = c.stored;
            for s in &c.sets {
                v[s.at] = slots[s.slot];
            }
        }
        for (c, v) in self.curves.iter().zip(&mut out.curves) {
            v.copy_from_slice(&c.stored);
            for k in &c.coords {
                v[k.row][k.axis] = slots[k.slot];
            }
        }
        for (i, v) in self.influences.iter().zip(&mut out.influences) {
            *v = match *i {
                Ok(slot) => slots[slot],
                Err(stored) => stored,
            };
        }
        Ok(())
    }

    /// Whether a curve has hooks that move points (else [`Values::hooks`] does nothing).
    pub fn has_hooks(&self) -> bool {
        self.curves.iter().any(|c| !c.hooks.is_empty())
    }

    /// The curves' hooks, once `out.matrix_world` and `out.bones` are filled (`armatures`: the object of each of
    /// `out.bones`). A curve with hooks that move points goes through [`curve::evaluate_curve`] (it allocates its
    /// splines for the frame).
    pub fn hooks(&self, armatures: &[usize], out: &mut Frame) -> Result<()> {
        for (c, rows) in self.curves.iter().zip(&mut out.curves) {
            if c.hooks.is_empty() {
                continue;
            }
            let mut hooks = Vec::with_capacity(c.hooks.len());
            for h in &c.hooks {
                let mut hook = h.hook.clone();
                hook.target = match h.target {
                    Target::Object(o) => *out.matrix_world.get(o).ok_or_else(|| anyhow!("hooks: no matrix_world {o}"))?,
                    Target::Bone(o, b) => {
                        let a = armatures.iter().position(|&x| x == o).ok_or_else(|| anyhow!("hooks: object {o} is not an armature of the frame"))?;
                        out.matrix_world[o] * out.bones[a][b]
                    }
                };
                hooks.push(hook);
            }
            let mut splines = c.splines.clone();
            let mut r = 0;
            for s in &mut splines {
                match s {
                    Spline::Points(p) => {
                        for q in p.iter_mut() {
                            *q = DVec4::from_array(rows[r]);
                            r += 1;
                        }
                    }
                    Spline::Bezier(p) => {
                        for q in p.iter_mut() {
                            q.handle_left = DVec4::from_array(rows[r]).truncate();
                            q.co = DVec4::from_array(rows[r + 1]).truncate();
                            q.handle_right = DVec4::from_array(rows[r + 2]).truncate();
                            r += 3;
                        }
                    }
                }
            }
            let world = out.matrix_world[c.object];
            let moved = curve::evaluate_curve(&splines, &[], &world, &hooks, true)?;
            let mut r = 0;
            for s in &moved {
                match s {
                    Spline::Points(p) => {
                        for q in p {
                            rows[r] = q.to_array();
                            r += 1;
                        }
                    }
                    Spline::Bezier(p) => {
                        for q in p {
                            for v in [q.handle_left, q.co, q.handle_right] {
                                rows[r] = v.extend(1.0).to_array();
                                r += 1;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The curves' hooks that name no points (they move nothing): `(curve object, modifier name)`.
    pub fn idle_hooks(scene: &Scene) -> Result<Vec<(String, String)>> {
        let mut idle = Vec::new();
        for o in scene.objects.iter().filter(|o| o.kind == "CURVE") {
            for m in o.modifiers.iter().filter(|m| m.kind == "HOOK") {
                if m.i64s("vertex_indices")?.is_empty() {
                    idle.push((o.name.clone(), m.name.clone()));
                }
            }
        }
        Ok(idle)
    }

    pub fn unsupported(&self) -> &[Unsupported] {
        &self.unsupported
    }
}
