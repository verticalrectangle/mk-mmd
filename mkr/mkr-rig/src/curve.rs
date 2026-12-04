//! Curve objects: their control points from curves and hooks on every frame.
//!
//! A curve object's control points on a frame, in the object's space, as Blender 4.2's evaluated curve holds them
//! before it is tessellated: each point's stored coordinates with its keyed channels (`splines[s].points[p].co[i]`,
//! `bezier_points[p].co / handle_left / handle_right[i]`, their curves' values given by the caller) put in, then the
//! object's Hook modifiers in their order ([`evaluate_curve`]).
//!
//! A hook moves the points it names (`vertex_indices`: a poly or NURBS point is one index, a Bezier point three:
//! left handle, point, right handle; indices past the last point are ignored as Blender ignores them) towards where
//! the hook's matrix takes them: `H = object_world⁻¹ · target · matrix_inverse` (`target` is the hook object's world
//! matrix, or its armature's world matrix times the pose bone's `matrix`). A point `p` becomes `p + w (H p - p)` with
//! `w` the hook's strength times its falloff at the point's distance from `center` (with `use_falloff_uniform`, the
//! offset taken through `matrix_inverse`'s linear part: the cases show it is that matrix, not `H` nor the object's):
//! `t = 1 - d / radius` then `NONE` 1, `CONSTANT` 1, `LINEAR` t, `SHARP` t², `SMOOTH`
//! 3t² - 2t³, `ROOT` √t, `SPHERE` √(t(2 - t)), `INVERSE_SQUARE` 1 - d²/radius²; 0 beyond the radius; a radius of 0
//! is no falloff. A NURBS point's weight is not moved. A hook without indices (and a curve has no vertex groups)
//! moves nothing.
//!
//! `Err` (not implemented): the `CURVE` falloff; a Bezier spline with a handle that is not `FREE` once its points
//! move (Blender recomputes such handles from the moved points); a 2D curve once its points move.
//!
//! Where ours differs from Blender: Blender computes in 32-bit floats, we in 64-bit.

use crate::math::{DMat4, DVec3, DVec4};
use anyhow::{bail, Result};

/// A Bezier control point: its handles and its point; `free_handles` when both handle types are `FREE`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BezierPoint {
    pub handle_left: DVec3,
    pub co: DVec3,
    pub handle_right: DVec3,
    pub free_handles: bool,
}

/// A spline's control points.
#[derive(Clone, Debug, PartialEq)]
pub enum Spline {
    /// A poly or NURBS spline's points `(x, y, z, w)`.
    Points(Vec<DVec4>),
    Bezier(Vec<BezierPoint>),
}

/// Which coordinate of a Bezier point a keyed channel holds (`co` for poly and NURBS points too).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Field {
    Co,
    HandleLeft,
    HandleRight,
}

/// A keyed channel's value on the frame: `splines[spline]`'s point `point`, its `field`'s component `axis`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyedValue {
    pub spline: usize,
    pub point: usize,
    pub field: Field,
    pub axis: usize,
    pub value: f64,
}

/// A hook's falloff type (`falloff_type`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Falloff {
    None,
    Constant,
    Linear,
    Smooth,
    Sphere,
    Root,
    Sharp,
    InverseSquare,
}

impl Falloff {
    pub fn from_blender(kind: &str) -> Result<Self> {
        Ok(match kind {
            "NONE" => Self::None,
            "CONSTANT" => Self::Constant,
            "LINEAR" => Self::Linear,
            "SMOOTH" => Self::Smooth,
            "SPHERE" => Self::Sphere,
            "ROOT" => Self::Root,
            "SHARP" => Self::Sharp,
            "INVERSE_SQUARE" => Self::InverseSquare,
            _ => bail!("hook falloff {kind} not implemented"),
        })
    }
}

/// A Hook modifier's settings and its target's matrix on the frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Hook {
    pub vertex_indices: Vec<usize>,
    /// The hook object's `matrix_world`, or (a bone subtarget) its `matrix_world @ pose_bone.matrix`.
    pub target: DMat4,
    pub matrix_inverse: DMat4,
    pub center: DVec3,
    pub strength: f64,
    pub falloff: Falloff,
    pub falloff_radius: f64,
    pub use_falloff_uniform: bool,
}

impl Hook {
    /// The share of the way to its hooked place a point at `co` moves.
    fn weight(&self, co: DVec3) -> f64 {
        if self.falloff == Falloff::None || self.falloff_radius == 0.0 {
            return self.strength;
        }
        let offset = co - self.center;
        let d = if self.use_falloff_uniform { self.matrix_inverse.transform_vector3(offset) } else { offset }.length();
        let radius = self.falloff_radius;
        if d > radius {
            return 0.0;
        }
        if d == 0.0 {
            return self.strength;
        }
        let t = 1.0 - d / radius;
        let shape = match self.falloff {
            Falloff::None | Falloff::Constant => 1.0,
            Falloff::Linear => t,
            Falloff::Sharp => t * t,
            Falloff::Smooth => t * t * (3.0 - 2.0 * t),
            Falloff::Root => t.sqrt(),
            Falloff::Sphere => (t * (2.0 - t)).sqrt(),
            Falloff::InverseSquare => 1.0 - (d / radius).powi(2),
        };
        shape * self.strength
    }
}

/// A curve object's control points on the frame, in its space: `splines` (as stored) with the `keys` put in, then
/// `hooks` in their order. `three_d` is the curve's `dimensions == '3D'`.
pub fn evaluate_curve(
    splines: &[Spline],
    keys: &[KeyedValue],
    object_world: &DMat4,
    hooks: &[Hook],
    three_d: bool,
) -> Result<Vec<Spline>> {
    let mut out = splines.to_vec();
    if keys.is_empty() && hooks.iter().all(|h| h.vertex_indices.is_empty()) {
        return Ok(out);
    }
    if !three_d {
        bail!("moving the points of a 2D curve not implemented");
    }
    for spline in &out {
        if let Spline::Bezier(points) = spline {
            if points.iter().any(|p| !p.free_handles) {
                bail!("moving a Bezier spline whose handles are not FREE not implemented");
            }
        }
    }
    for k in keys {
        let Some(spline) = out.get_mut(k.spline) else { bail!("keyed spline {} out of range", k.spline) };
        match spline {
            Spline::Points(points) => {
                let Some(p) = points.get_mut(k.point) else { bail!("keyed point {} out of range", k.point) };
                if k.field != Field::Co || k.axis > 3 {
                    bail!("keyed channel {:?}[{}] of a poly or NURBS point", k.field, k.axis);
                }
                p[k.axis] = k.value;
            }
            Spline::Bezier(points) => {
                let Some(p) = points.get_mut(k.point) else { bail!("keyed point {} out of range", k.point) };
                if k.axis > 2 {
                    bail!("keyed channel {:?}[{}] of a Bezier point", k.field, k.axis);
                }
                let v = match k.field {
                    Field::Co => &mut p.co,
                    Field::HandleLeft => &mut p.handle_left,
                    Field::HandleRight => &mut p.handle_right,
                };
                v[k.axis] = k.value;
            }
        }
    }
    if hooks.is_empty() {
        return Ok(out);
    }
    let to_object = object_world.inverse();
    for hook in hooks {
        let h = to_object * hook.target * hook.matrix_inverse;
        let mut indices = hook.vertex_indices.clone();
        indices.sort_unstable();
        let hooked = |i: usize| indices.binary_search(&i).is_ok();
        let apply = |co: &mut DVec3| *co += hook.weight(*co) * (h.transform_point3(*co) - *co);
        let mut index = 0;
        for spline in &mut out {
            match spline {
                Spline::Points(points) => {
                    for p in points.iter_mut() {
                        if hooked(index) {
                            let mut co = p.truncate();
                            apply(&mut co);
                            *p = co.extend(p.w);
                        }
                        index += 1;
                    }
                }
                Spline::Bezier(points) => {
                    for p in points.iter_mut() {
                        for co in [&mut p.handle_left, &mut p.co, &mut p.handle_right] {
                            if hooked(index) {
                                apply(co);
                            }
                            index += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
