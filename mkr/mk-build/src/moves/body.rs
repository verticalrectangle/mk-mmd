//! A member's body as its moves need it, from its bones and meshes at rest: the landmarks ([`Marks`](super::Marks)), what its
//! hands stay off, which wink shuts which eye.

use crate::fingers as fg;
use crate::nums::Table;
use anyhow::Result;
use glam::{DMat3, DMat4, DVec3};
use mk_base::np::py_round;
use mk_base::xf::{BVHTree, Matrix3, Vector3};
use serde_json::{Value, json};
use std::collections::HashSet;

/// The mouth from the head bone's head (an MMD head sits on the neck's top).
const MOUTH: [f64; 3] = [0.0, -0.06, 0.012];
/// The eyes from there, for a rig without eye bones.
const EYES: [f64; 3] = [0.0, -0.05, 0.07];
/// The semantic bones of an arm, without their numbers and sides.
const ARM: [&str; 10] = ["arm", "arm_twist", "elbow", "wrist_twist", "wrist", "thumb", "index", "middle", "ring", "little"];

/// A skinned mesh at rest: flat columns, and `world` from its own axes to the frame it is read in.
#[derive(Clone, Copy)]
pub struct Skinned<'a> {
    pub at: &'a [[f32; 3]],
    /// Face f's vertices are `corners[faces[f]..faces[f + 1]]`.
    pub corners: &'a [u32],
    pub faces: &'a [u32],
    pub groups: &'a [String],
    /// Vertex v's weights are `deform[v]..deform[v + 1]` of the next two.
    pub deform: &'a [u32],
    pub deform_groups: &'a [u32],
    pub deform_weights: &'a [f32],
    pub world: DMat4,
}

impl<'a> Skinned<'a> {
    pub fn points(&self) -> impl Iterator<Item = DVec3> + 'a {
        let world = self.world;
        self.at.iter().map(move |p| world.transform_point3(DVec3::from_array(p.map(f64::from))))
    }

    pub fn polygons(&self) -> impl Iterator<Item = &'a [u32]> + 'a {
        let corners = self.corners;
        self.faces.windows(2).map(move |w| &corners[w[0] as usize..w[1] as usize])
    }

    pub fn weights(&self, vertex: usize) -> impl Iterator<Item = (u32, f32)> + 'a {
        let (a, b) = (self.deform[vertex] as usize, self.deform[vertex + 1] as usize);
        self.deform_groups[a..b].iter().copied().zip(self.deform_weights[a..b].iter().copied())
    }
}

/// Each vertex's heaviest group among those that are bones, the first of equal weights; None for a vertex in none (mmd_tools
/// also makes groups that are not bones, `mmd_edge_scale`).
pub fn tops(m: &Skinned, is_bone: &dyn Fn(&str) -> bool) -> Vec<Option<u32>> {
    let bone: Vec<bool> = m.groups.iter().map(|g| is_bone(g)).collect();
    (0..m.at.len())
        .map(|v| {
            let own = m.weights(v).filter(|(g, _)| bone.get(*g as usize) == Some(&true));
            own.fold(None, |best: Option<(u32, f32)>, e| if best.is_none_or(|b| e.1 > b.1) { Some(e) } else { best }).map(|b| b.0)
        })
        .collect()
}

/// A member's bones at rest: `head` and `tail` in the member's own frame by semantic name.
pub struct Bones<'a> {
    pub head: &'a dyn Fn(&str) -> Option<Vector3>,
    pub tail: &'a dyn Fn(&str) -> Option<Vector3>,
}

fn r4(v: Vector3) -> Value {
    json!(v.to_f64().map(|c| py_round(c, 4)))
}

/// The landmarks of a member in its own frame from its bones at rest, as [`Marks::read`](super::Marks::read) takes them;
/// the arm at rest ([`arm_rest`]), the hand ([`hand_frame`]) and the pupil ([`pupil`]) are put in beside. Fails with the name
/// of a bone that is missing.
pub fn landmarks(bones: &Bones) -> Result<Table> {
    let need = |f: &dyn Fn(&str) -> Option<Vector3>, n: &str| f(n).ok_or_else(|| anyhow::anyhow!("no bone {n:?}"));
    let head = |n: &str| need(bones.head, n);
    let mut out = Table::new();
    for (name, bone) in [("arm.L", "arm.L"), ("arm.R", "arm.R"), ("chest", "upper_body2"), ("waist", "upper_body")] {
        out.insert(name.into(), r4(head(bone)?));
    }
    let h = head("head")?;
    out.insert("mouth".into(), r4(h + Vector3::from(MOUTH)));
    let eyes = (bones.head)("eye.L").zip((bones.head)("eye.R"));
    out.insert("eye".into(), r4(eyes.map_or_else(|| h + Vector3::from(EYES), |(l, r)| (l + r) / 2.0f32)));
    let mean = |f: &dyn Fn(&str) -> Result<f64>| Ok::<_, anyhow::Error>(json!(py_round((f("L")? + f("R")?) / 2.0, 4)));
    let between = |a: &str, b: &str| mean(&|s| Ok((head(&format!("{b}.{s}"))? - head(&format!("{a}.{s}"))?).length()));
    out.insert("reach".into(), between("arm", "wrist")?);
    out.insert("upper".into(), between("arm", "elbow")?);
    out.insert("fore".into(), between("elbow", "wrist")?);
    let hand = mean(&|s| Ok((need(bones.tail, &format!("middle3.{s}"))? - head(&format!("wrist.{s}"))?).length()))?;
    out.insert("hand".into(), hand);
    if let Some((l, r)) = eyes {
        out.insert("eye_dx".into(), json!(py_round(f64::from((l - r)[0]).abs() / 2.0, 4)));
    }
    Ok(out)
}

/// The landmark `pupil`: the left pupil as it shows, the right one mirrored onto it and the two averaged: the middle, by area,
/// of the faces whose every vertex its eye bone moves most (an MMD eye's iris and pupil are a mesh of their own a few
/// centimetres in front of the eye bone, and off its axis). `eyes` the two eye bones' own names. None for a model whose eyes
/// no face follows (eyes drawn on the face).
pub fn pupil(meshes: &[Skinned], is_bone: &dyn Fn(&str) -> bool, eyes: [&str; 2]) -> Option<[f64; 3]> {
    let mut sum = [(DVec3::ZERO, 0.0); 2];
    for m in meshes.iter().filter(|m| m.groups.iter().any(|g| eyes.contains(&g.as_str()))) {
        let top = tops(m, is_bone);
        let eye: Vec<Option<usize>> = m.groups.iter().map(|g| eyes.iter().position(|e| e == g)).collect();
        for f in m.polygons() {
            let Some(first) = top[f[0] as usize] else { continue };
            let Some(e) = eye[first as usize].filter(|_| f.iter().all(|&v| top[v as usize] == Some(first))) else { continue };
            let (middle, area) = polygon(m.at, f);
            sum[e].0 += area * m.world.transform_point3(middle);
            sum[e].1 += area;
        }
    }
    let [l, r] = sum.map(|(p, a)| (a != 0.0).then(|| p / a));
    Some((0.5 * (l? + r? * DVec3::new(-1.0, 1.0, 1.0))).to_array().map(|c| py_round(c, 4)))
}

/// A face's middle (its corners' mean) and area, as a mesh keeps them: 32-bit.
fn polygon(at: &[[f32; 3]], f: &[u32]) -> (DVec3, f64) {
    let p = |i: usize| DVec3::from_array(at[f[i % f.len()] as usize].map(f64::from));
    let middle = (0..f.len()).fold(DVec3::ZERO, |s, i| s + p(i)) / f.len() as f64;
    let twice = (0..f.len()).fold(DVec3::ZERO, |s, i| s + (p(i) - p(0)).cross(p(i + 1) - p(0)));
    (middle.as_vec3().as_dvec3(), f64::from((0.5 * twice.length()) as f32))
}

/// An arm at rest: its bones' heads in the armature's frame, and in the world the way its wrist bone points and its palm's
/// normal.
#[derive(Clone, Copy)]
pub struct RestLimb {
    pub shoulder: Vector3,
    pub elbow: Vector3,
    pub wrist: Vector3,
    pub dir: Vector3,
    pub palm: Vector3,
}

/// The landmark `arm_rest`: the upper arm's direction, the forearm's, the way the wrist bone points and the palm's normal in
/// the member's own frame, with the right arm mirrored onto the left and the two averaged. `own`: from the armature to that
/// frame; `world`: the armature's turn in the world.
pub fn arm_rest(arms: &[RestLimb; 2], own: &Matrix3, world: &Matrix3) -> Option<Value> {
    let (own, back) = (own.normalized(), world.normalized().inverted()?);
    let mut sum = [Vector3::default(); 4];
    for (a, x) in arms.iter().zip([1.0f32, -1.0]) {
        for (s, v) in sum.iter_mut().zip([a.elbow - a.shoulder, a.wrist - a.elbow, back * a.dir, back * a.palm]) {
            let v = (own * v).normalized();
            *s += Vector3::from([x * v[0], v[1], v[2]]);
        }
    }
    let [upper, fore, dir, palm] = sum.map(|v| v.normalized().to_f64().map(|c| py_round(c, 5)));
    Some(json!({"upper": upper, "fore": fore, "dir": dir, "palm": palm}))
}

/// The landmark `fingers`: the left hand at rest in the hand's own frame (x the way the wrist bone points, y the palm normal
/// square to it, z = x cross y; metres from the wrist's head), with the right hand mirrored onto it (its z turned over) and
/// the two averaged. `hands`: each side's chains, palm, finger ends and radii at rest in the world, where its wrist is and the
/// way its wrist bone points.
pub fn hand_frame(hands: &[(fg::Hand, DVec3, DVec3); 2]) -> fg::Hand {
    let [l, r] = [(&hands[0], 1.0), (&hands[1], -1.0)].map(|((h, o, way), z)| {
        let x = *way / way.length();
        let y = h.palm - h.palm.dot(x) * x;
        let y = y / y.length();
        let own = DMat3::from_cols(x, y, x.cross(y) * z).transpose();
        fg::Hand {
            points: std::array::from_fn(|f| h.points[f].iter().map(|p| own * (*p - *o)).collect()),
            palm: own * h.palm,
            tips: h.tips.map(|t| t.map(|t| own * (t - *o))),
            radii: h.radii,
        }
    });
    let r5 = |v: DVec3| DVec3::from_array(v.to_array().map(|c| mk_base::np::round(c, 5)));
    let palm = l.palm + r.palm;
    fg::Hand {
        points: std::array::from_fn(|f| {
            let (a, b) = (&l.points[f], &r.points[f]);
            let both = a.len() == b.len();
            (0..a.len()).map(|i| r5(if both { 0.5 * (a[i] + b[i]) } else { a[i] })).collect()
        }),
        palm: r5(palm / palm.length()),
        tips: std::array::from_fn(|f| l.tips[f].map(|a| r5(r.tips[f].map_or(a, |b| 0.5 * (a + b))))),
        radii: std::array::from_fn(|f| l.radii[f].map(|a| py_round(r.radii[f].map_or(a, |b| 0.5 * (a + b)), 5))),
    }
}

/// Whether a semantic bone is part of an arm.
pub fn is_arm(semantic: &str) -> bool {
    let Some((stem, "L" | "R")) = semantic.split_once('.') else { return false };
    ARM.contains(&stem.trim_end_matches(|c: char| c.is_ascii_digit()).replace("_tip", "").as_str())
}

/// What a hand stays off: the faces of a member's meshes, in its own frame and the pose they have, with a vertex on no arm.
pub struct Body(BVHTree);

impl Body {
    /// `arms`: the arm's bones, whose vertices take their faces out; `soft`: bones whose faces make way, when every vertex is
    /// one's (by each vertex's heaviest bone). None without a face left.
    pub fn new(
        meshes: &[Skinned],
        is_bone: &dyn Fn(&str) -> bool,
        arms: &HashSet<&str>,
        soft: &HashSet<&str>,
    ) -> Result<Option<Body>> {
        let (mut verts, mut corners, mut offsets) = (Vec::<Vector3>::new(), Vec::new(), vec![0u32]);
        for m in meshes {
            let top = tops(m, is_bone);
            let of = |set: &HashSet<&str>| m.groups.iter().map(|g| set.contains(g.as_str())).collect::<Vec<_>>();
            let (arm, gives) = (of(arms), of(soft));
            let first = verts.len() as u32;
            verts.extend(m.points().map(Vector3::from));
            let is = |set: &[bool], v: u32| top[v as usize].is_some_and(|g| set[g as usize]);
            for f in m.polygons() {
                if !f.iter().any(|&v| is(&arm, v)) && !f.iter().all(|&v| is(&gives, v)) {
                    corners.extend(f.iter().map(|v| v + first));
                    offsets.push(corners.len() as u32);
                }
            }
        }
        if offsets.len() == 1 {
            return Ok(None);
        }
        Ok(Some(Body(BVHTree::from_flat(&verts, &corners, &offsets, 0.0)?)))
    }

    /// The smallest distance (m) from the points to it: a [`Clear`](super::Clear).
    pub fn clear(&self, points: &[DVec3]) -> f64 {
        let near = |p: &DVec3| self.0.find_nearest((*p).into(), None).map(|h| f64::from(h.distance));
        points.iter().filter_map(near).fold(f64::INFINITY, f64::min)
    }
}

/// Where a morph moves a mesh: the mean x (the member's left) of the vertices it moves, None when it moves none. `base` and
/// `to` the shape's own and its basis, `world` from the mesh to the member's frame.
pub fn morph_side<'a>(shapes: impl IntoIterator<Item = (&'a [[f32; 3]], &'a [[f32; 3]], DMat4)>) -> Option<f64> {
    let mut x = Vec::new();
    for (base, to, world) in shapes {
        let row = world.row(0);
        x.extend(base.iter().zip(to).filter_map(|(b, t)| {
            let (b, t) = (DVec3::from_array(b.map(f64::from)), DVec3::from_array(t.map(f64::from)));
            (b.distance(t) > 1e-5).then(|| b.dot(row.truncate()) + row.w)
        }));
    }
    (!x.is_empty()).then(|| mk_base::np::sum(&x) / x.len() as f64)
}

/// The semantic winks that shut the member's left eye and its right: models name them from either side (some close the left
/// eye with `ウィンク`, others the eye on the left of the picture). `left`, `right`: where `wink_l` and `wink_r` move the mesh
/// ([`morph_side`]). None when it cannot tell (a wink missing, or both on one side).
pub fn wink_sides(left: Option<f64>, right: Option<f64>) -> Option<[&'static str; 2]> {
    let (l, r) = (left?, right?);
    (l * r < 0.0).then_some(if l > 0.0 { ["wink_l", "wink_r"] } else { ["wink_r", "wink_l"] })
}
