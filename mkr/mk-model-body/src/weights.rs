//! The skin's weights (`body_weights.py`): analytic and smooth, no per-vertex painting.
//!
//! Every piece skins along its own chain of bones with smooth blends round the joints: the torso along the spine by height
//! (and the shoulder girdle), an arm along 腕 > 腕捩 > ひじ > 手捩 > 手首 (the twist bones take a long ramp so a twist never
//! collapses the skin), the hand from 手首 by its own weights, a leg along 足 > ひざ > 足首.

use crate::geom::smoothstep;
use crate::hand::{BONES, Row};
use crate::shape::Shape;
use glam::DVec3;
use rayon::prelude::*;

/// Shares of `N` bones in a row at `s`: bone j hands over to the next round `joints[j]`, half of the way `widths[j]` before
/// it. They sum to one; blends that overlap are made monotone.
pub fn chain<const N: usize>(s: f64, joints: &[f64], widths: &[f64]) -> [f64; N] {
    let mut before = 0.0;
    std::array::from_fn(|j| {
        let upto = match joints.get(j) {
            Some(joint) => {
                let h = widths[j].max(1e-6);
                (1.0 - smoothstep((s - (joint - h)) / (2.0 * h))).max(before)
            }
            None => 1.0,
        };
        let share = upto - before;
        before = upto;
        share
    })
}

/// Weights by bone, each a column over the whole mesh.
#[derive(Clone, Debug, Default)]
pub struct Weights {
    pub columns: Vec<(String, Vec<f64>)>,
    verts: usize,
}

impl Weights {
    pub fn new(verts: usize) -> Weights {
        Weights { columns: Vec::new(), verts }
    }

    fn column(&mut self, bone: &str) -> &mut [f64] {
        let i = self.columns.iter().position(|c| c.0 == bone).unwrap_or_else(|| {
            self.columns.push((bone.to_owned(), vec![0.0; self.verts]));
            self.columns.len() - 1
        });
        &mut self.columns[i].1
    }

    /// Adds rows over `bones`: a vertex of the mesh and its shares.
    pub fn add<const N: usize>(&mut self, bones: &[String; N], rows: &[(u32, [f64; N])]) {
        for (b, bone) in bones.iter().enumerate() {
            let column = self.column(bone);
            rows.iter().for_each(|(v, w)| column[*v as usize] += w[b]);
        }
    }

    /// Every vertex's weights made to sum to one; how many had none.
    pub fn normalise(&mut self) -> Result<(), usize> {
        let mut total = vec![0.0; self.verts];
        for (_, c) in &self.columns {
            total.iter_mut().zip(c).for_each(|(t, w)| *t += w);
        }
        let bare = total.iter().filter(|t| **t < 1e-9).count();
        if bare > 0 {
            return Err(bare);
        }
        self.columns.par_iter_mut().for_each(|(_, c)| c.iter_mut().zip(&total).for_each(|(w, t)| *w /= t));
        Ok(())
    }

    /// The flesh a bust grew follows the chest: at each vertex, of what a shoulder or an arm takes there, `share` goes over
    /// to 上半身2, so a breast keeps its shape when an arm swings down instead of being pulled in with it.
    pub fn follow_chest(&mut self, share: &[(u32, f64)]) {
        const GIRDLE: [&str; 6] = ["肩", "腕", "腕捩", "ひじ", "手捩", "手首"];
        let mut moved = vec![0.0; share.len()];
        for (name, c) in &mut self.columns {
            if name.strip_prefix(['左', '右']).is_some_and(|n| GIRDLE.contains(&n)) {
                for ((v, share), moved) in share.iter().zip(&mut moved) {
                    let w = c[*v as usize] * share;
                    c[*v as usize] -= w;
                    *moved += w;
                }
            }
        }
        let chest = self.column("上半身2");
        share.iter().zip(moved).for_each(|((v, _), w)| chest[*v as usize] += w);
    }

    /// The four largest weights of every vertex, those under 1e-4 dropped, summing to one (what PMX skinning holds); bones
    /// left with none are gone.
    pub fn capped(mut self) -> Vec<(String, Vec<f64>)> {
        const FLOOR: f64 = 1e-4;
        const KEEP: usize = 4;
        let mut row = Vec::with_capacity(self.columns.len());
        for v in 0..self.verts {
            row.clear();
            row.extend(self.columns.iter().enumerate().filter(|(_, c)| c.1[v] > 0.0).map(|(i, c)| (i, c.1[v])));
            row.sort_by(|a, b| b.1.total_cmp(&a.1));
            let kept = |(k, w): (usize, f64)| if k < KEEP && w >= FLOOR { w } else { 0.0 };
            let total: f64 = row.iter().enumerate().map(|(k, w)| kept((k, w.1))).sum();
            for (k, &(i, w)) in row.iter().enumerate() {
                self.columns[i].1[v] = kept((k, w)) / total.max(1e-12);
            }
        }
        self.columns.retain(|c| c.1.iter().any(|w| *w > 0.0));
        self.columns
    }
}

const JP: [&str; 2] = ["左", "右"];

fn sided<const N: usize>(right: bool, stems: [&str; N]) -> [String; N] {
    stems.map(|s| format!("{}{s}", JP[right as usize]))
}

/// The spine's bones, and what each side's shoulder, arm and thigh take of the torso.
pub fn spine_bones() -> [String; 10] {
    ["下半身", "上半身", "上半身2", "首", "左肩", "左腕", "左足", "右肩", "右腕", "右足"].map(String::from)
}

/// The torso's shares at a height and a place across, over [`spine_bones`].
pub struct Spine {
    joints: [f64; 3],
    chest: f64,
    /// By side: shoulder, arm and leg joints.
    sides: [[DVec3; 3]; 2],
}

impl Spine {
    pub fn new(shape: &Shape) -> Spine {
        let z = |n: &str| shape.at(n).z;
        // 首 has it all from just below the seam ring
        let top = z("neck") - 0.0185;
        Spine {
            joints: [0.5 * (z("lower_body") + z("upper_body")) + 0.004, z("upper_body2") - 0.002, top - 0.012],
            chest: z("upper_body2"),
            sides: ['L', 'R'].map(|s| ["shoulder", "arm", "leg"].map(|n| shape.on(n, s))),
        }
    }

    pub fn at(&self, z: f64, x: f64) -> [f64; 10] {
        let mut w = [0.0; 10];
        w[..4].copy_from_slice(&chain::<4>(z, &self.joints, &[0.030, 0.035, 0.016]));
        let side = if x > 0.0 { 0 } else if x < 0.0 { 1 } else { return w };
        let [shoulder, arm, leg] = self.sides[side];
        let u = x.abs();
        // 肩 takes the trapezius and the top of the shoulder, 腕 a share near the arm's root. Inboard of the joint only half
        // of it: skin half on 腕 over the top of the shoulder rose into a peak when the arm swung down, and with none of it
        // there the skin sank into a groove at the front of the shoulder.
        let lateral = smoothstep((u - (shoulder.x.abs() - 0.012)) / (arm.x.abs() - shoulder.x.abs() + 0.012).max(1e-3));
        let high = smoothstep((z - (self.chest + 0.03)) / 0.06);
        let off_neck = smoothstep((u - 0.030) / 0.025);
        let by_shoulder = 0.80 * lateral * high * off_neck;
        let d = (u - arm.x.abs()).hypot(z - arm.z);
        let by_arm = 0.75 * (-(d / 0.066) * (d / 0.066)).exp() * off_neck;
        let inboard = 1.0 - smoothstep((u - (arm.x.abs() - 0.040)) / 0.035);
        let (by_shoulder, by_arm) = (by_shoulder + 0.5 * by_arm * inboard, by_arm * (1.0 - 0.5 * inboard));
        let both = by_shoulder + by_arm;
        let take = both.clamp(0.0, 0.92);
        let share = if both > 1e-9 { by_shoulder / both } else { 0.0 };
        let at = 4 + 3 * side;
        w.iter_mut().for_each(|w| *w *= 1.0 - take);
        w[at] = take * share;
        w[at + 1] = take * (1.0 - share);
        // the pelvis splits into the thighs below the crotch
        let take = 0.95 * smoothstep((leg.z + 0.045 - z) / 0.075) * smoothstep((u - 0.012) / 0.040);
        w.iter_mut().for_each(|w| *w *= 1.0 - take);
        w[at + 2] = take;
        w
    }
}

pub fn arm_bones(right: bool) -> [String; 7] {
    let [a, b, c, d, e, f] = sided(right, ["腕", "腕捩", "ひじ", "手捩", "手首", "肩"]);
    [a, b, c, d, e, f, "上半身2".to_owned()]
}

/// 腕 > 腕捩 > ひじ > 手捩 > 手首 at arclength `s` from the shoulder joint; `upper` and `fore` are the arm's lengths.
fn arm_chain(s: f64, upper: f64, fore: f64) -> [f64; 5] {
    let joints = [0.40 * upper, upper, upper + 0.40 * fore, upper + fore];
    chain(s, &joints, &[0.30 * upper, 0.030, 0.30 * fore, 0.016])
}

/// An arm's shares at `s` (negative inside the torso), over [`arm_bones`]. The root follows the shoulder girdle and, on the
/// underarm's side, the chest: the deltoid keeps 腕.
pub fn arm_at(s: f64, p: DVec3, joint: DVec3, upper: f64, fore: f64) -> [f64; 7] {
    let root = 1.0 - smoothstep((s + 0.020) / 0.090);
    let inner = smoothstep((joint.x.abs() - p.x.abs()) / 0.030);
    let low = smoothstep((joint.z - p.z + 0.012) / 0.030);
    let shoulder = 0.45 * root;
    let chest = 0.62 * root * inner.max(0.6 * low);
    let [a, b, c, d, e] = arm_chain(s, upper, fore).map(|w| w * (1.0 - shoulder - chest));
    [a, b, c, d, e, shoulder, chest]
}

pub fn leg_bones(right: bool) -> [String; 4] {
    let [a, b, c] = sided(right, ["足", "ひざ", "足首"]);
    [a, b, c, "下半身".to_owned()]
}

/// A leg's shares at `s` from the hip joint (negative inside the pelvis, whose end is the lower body's), over [`leg_bones`].
pub fn leg_at(s: f64, knee: f64, ankle: f64) -> [f64; 4] {
    let pelvis = 1.0 - smoothstep((s + 0.020) / 0.075);
    let [a, b, c] = chain::<3>(s, &[knee, ankle - 0.002], &[0.045, 0.030]).map(|w| w * (1.0 - pelvis));
    [a, b, c, pelvis]
}

pub fn hand_bones(right: bool) -> [String; 20] {
    sided(right, [
        "腕", "腕捩", "ひじ", "手捩", "手首", "親指０", "親指１", "親指２", "人指１", "人指２", "人指３", "中指１", "中指２", "中指３", "薬指１",
        "薬指２", "薬指３", "小指１", "小指２", "小指３",
    ])
}

/// The hand's shares over [`hand_bones`]: its wrist end blends 手捩 into 手首 as the arm does, and what 手首 has there goes to
/// the hand's bones by its own weights (the asset's forearm stays on the wrist).
pub fn hand_at(along: f64, own: &Row, upper: f64, fore: f64) -> [f64; 20] {
    const _: () = assert!(BONES.len() == 17);
    let arm = arm_chain(upper + fore + along, upper, fore);
    let mut w = [0.0; 20];
    w[..4].copy_from_slice(&arm[..4]);
    w[4] = arm[4] * (own[0] + own[1]);
    for (w, own) in w[5..].iter_mut().zip(&own[2..]) {
        *w = arm[4] * own;
    }
    w
}

/// The bone a nail plate rides on: its digit's last.
pub fn nail_bone(right: bool, digit: usize) -> [String; 1] {
    sided(right, [["人指３", "中指３", "薬指３", "小指３", "親指２"][digit]])
}
