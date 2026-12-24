//! The body's sizes from the spec (`body_shape.py`), and what both skins take from them (`body_mesh.py`): the torso's cuts,
//! the neck's seam and the leg's centre line.
//!
//! `[proportions]` gives the landmarks and the section tables, over a measured slender figure's; `[body]` `land`, `dims` and
//! `hand` go over those. The finger joints are the hand's, not the landmarks'.

use crate::geom::{Chain, Pchip, argmax, fillet, unit};
use crate::hand::{self, Design, Placed};
use anyhow::{Context, Result, bail};
use glam::{DVec2, DVec3, dvec3};
use mk_base::np::{Mode, convolve, round};
use mk_base::table::{Table, number, vector};
use mk_model_core::body::{Foot, Seam};
use mk_model_core::skeleton::{Landmarks, mirror};
use mk_model_core::spec::Spec;

const LAND: [(&str, [f64; 3]); 23] = [
    ("root", [0.0, -0.0027, -0.0036]),
    ("center", [0.0, -0.0167, 0.8419]),
    ("groove", [0.0, -0.0167, 0.8564]),
    ("waist", [0.0, -0.0508, 0.8823]),
    ("lower_body", [0.0, -0.0508, 0.8766]),
    ("upper_body", [0.0, -0.0508, 0.8880]),
    ("upper_body2", [0.0, -0.0479, 0.9680]),
    ("neck", [0.0, 0.0020, 1.1563]),
    ("head", [0.0, -0.0045, 1.2041]),
    ("head_tip", [0.0001, -0.0133, 1.3483]),
    ("shoulder.L", [0.0438, 0.0084, 1.1265]),
    ("arm.L", [0.0868, 0.0057, 1.1206]),
    ("arm_twist.L", [0.1893, 0.0081, 1.0560]),
    ("elbow.L", [0.2539, 0.0132, 1.0140]),
    ("wrist_twist.L", [0.3395, 0.0089, 0.9702]),
    ("wrist.L", [0.3941, 0.0061, 0.9418]),
    ("leg.L", [0.0755, -0.0356, 0.7425]),
    ("knee.L", [0.0527, -0.0320, 0.4189]),
    ("ankle.L", [0.0602, -0.0008, 0.0936]),
    ("toe.L", [0.0569, -0.0796, 0.0390]),
    ("toe_end.L", [0.0538, -0.1566, 0.0000]),
    ("leg_ik.L", [0.0601, -0.0006, 0.0902]),
    ("toe_ik.L", [0.0538, -0.1566, 0.0000]),
];
const TORSO: [(&str, [f64; 24]); 4] = [
    ("z", [
        0.7220, 0.7410, 0.7600, 0.7790, 0.7980, 0.8170, 0.8360, 0.8550, 0.8740, 0.8930, 0.9120, 0.9310, 0.9500, 0.9690, 0.9880,
        1.0070, 1.0260, 1.0450, 1.0640, 1.0830, 1.1020, 1.1210, 1.1400, 1.1590,
    ]),
    ("width", [
        0.2110, 0.2336, 0.2458, 0.2408, 0.2322, 0.2215, 0.2027, 0.1864, 0.1708, 0.1555, 0.1426, 0.1337, 0.1359, 0.1412, 0.1506,
        0.1570, 0.1687, 0.1730, 0.1703, 0.1675, 0.1436, 0.1060, 0.0763, 0.0458,
    ]),
    ("y_front", [
        -0.0805, -0.1012, -0.1064, -0.1081, -0.1088, -0.1063, -0.1059, -0.1071, -0.1073, -0.1054, -0.1050, -0.1045, -0.1043,
        -0.1036, -0.1017, -0.1025, -0.1095, -0.0866, -0.0825, -0.0724, -0.0558, -0.0406, -0.0238, -0.0246,
    ]),
    ("y_back", [
        0.0462, 0.0547, 0.0584, 0.0587, 0.0564, 0.0495, 0.0390, 0.0243, 0.0154, 0.0080, 0.0056, 0.0066, 0.0141, 0.0218, 0.0333,
        0.0404, 0.0452, 0.0499, 0.0536, 0.0565, 0.0562, 0.0535, 0.0456, 0.0359,
    ]),
];
/// The widest cut of the torso the heights in [`torso_rows`] were tuned on; `leg_extra` raises them with the torso.
const TORSO_REF: f64 = 0.76;

/// The torso's cuts as the spec lists them, from the hips up.
#[derive(Clone, Debug)]
struct Torso {
    z: Vec<f64>,
    width: Vec<f64>,
    front: Vec<f64>,
    back: Vec<f64>,
}

#[derive(Clone, Debug)]
pub struct Shape {
    /// Semantic name -> position, both sides.
    pub land: Landmarks,
    torso: Torso,
    pub foot: Foot,
    pub hand: Design,
    /// The left hand's mesh at her wrist.
    pub placed: Placed,
    pub notes: Vec<String>,
}

fn landmarks(spec: &Spec, key: &str) -> Result<Vec<(String, DVec3)>> {
    let table = spec.table(key);
    table.iter().map(|(k, v)| Ok((k.clone(), DVec3::from_array(vector(v, format_args!("[{key}] {k}"))?)))).collect()
}

impl Shape {
    pub fn resolve(spec: &Spec) -> Result<Shape> {
        let mut notes = Vec::new();
        let mut land: Landmarks = LAND.iter().map(|(k, v)| (k.to_string(), DVec3::from_array(*v))).collect();
        let given = landmarks(spec, "proportions.landmarks")?;
        if given.is_empty() {
            notes.push("WARNING proportions.landmarks missing: built-in numbers used".to_owned());
        }
        let own = landmarks(spec, "body.land")?;
        land.extend(given.iter().chain(&own).cloned());
        let design = Design::read(spec)?;
        let placed = hand::place(&land, &design)?;
        let made = placed.landmarks();
        let mut ignored: Vec<&str> = given.iter().chain(&own).map(|g| g.0.as_str()).filter(|k| made.iter().any(|m| m.0 == *k)).collect();
        ignored.sort_unstable();
        ignored.dedup();
        if !ignored.is_empty() {
            let names = ignored.join(", ");
            notes.push(format!("WARNING finger landmarks {names} not used: the hand is made from its mesh ([body.hand] mesh)"));
        }
        land.extend(made);
        let right: Vec<_> = land.iter().filter_map(|(k, v)| Some((k.strip_suffix(".L")?.to_owned() + ".R", mirror(*v)))).collect();
        land.extend(right);
        Ok(Shape { land, torso: torso(spec)?, foot: foot(spec)?, hand: design, placed, notes })
    }

    pub fn at(&self, name: &str) -> DVec3 {
        self.land[name]
    }

    pub fn on(&self, name: &str, side: char) -> DVec3 {
        self.land[&format!("{name}.{side}")]
    }
}

fn torso(spec: &Spec) -> Result<Torso> {
    let (given, over) = (spec.table("proportions.sections.torso"), spec.table("body.dims.torso"));
    let column = |i: usize| -> Result<Vec<f64>> {
        let (key, built_in) = &TORSO[i];
        let Some(v) = over.get(*key).or_else(|| given.get(*key)) else {
            if !given.is_empty() {
                bail!("[proportions.sections.torso] needs `{key}`");
            }
            return Ok(built_in.to_vec());
        };
        let what = format!("[proportions.sections.torso] {key}");
        v.as_array().with_context(|| format!("{what}: expected a list of numbers"))?.iter().map(|v| number(v, &what)).collect()
    };
    let t = Torso { z: column(0)?, width: column(1)?, front: column(2)?, back: column(3)? };
    if [t.width.len(), t.front.len(), t.back.len()] != [t.z.len(); 3] || t.z.len() < 4 {
        bail!("[proportions.sections.torso] z, width, y_front and y_back must be lists of one length, four cuts at least");
    }
    Ok(t)
}

fn foot(spec: &Spec) -> Result<Foot> {
    let (given, over) = (spec.table("proportions.sections.foot"), spec.table("body.dims.foot"));
    let read = |t: &toml::Table, f: Foot| -> Result<Foot> {
        let t = Table::new(t, "[proportions.sections.foot]");
        Ok(Foot {
            length: t.f64("foot_length", f.length)?,
            width: t.f64("foot_width", f.width)?,
            inner_floor_z: t.f64("foot_inner_floor_z", f.inner_floor_z)?,
            shoe_y: t.vec("shoe_y", f.shoe_y)?,
            bend_radius: t.f64("bend_radius", f.bend_radius)?,
            path_z: t.f64("path_z", f.path_z)?,
        })
    };
    let built_in = Foot { length: 0.1696, width: 0.0700, inner_floor_z: 0.0229, shoe_y: [-0.1475, 0.0475], bend_radius: 0.028, path_z: 0.0475 };
    read(&over, read(&given, built_in)?)
}

/// A cut of the torso: its height, half width, front and back y.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub z: f64,
    pub half_width: f64,
    pub front: f64,
    pub back: f64,
}

/// The torso's cuts: the pelvis tapers into the crotch below the hips (the spec's cuts include the thighs there), and extra
/// rows refine the shoulder line where it turns into the neck. The last is the neck's seam, a plain ellipse.
pub fn torso_rows(shape: &Shape) -> Vec<Row> {
    let t = &shape.torso;
    let hip = argmax(t.width.iter().copied()).unwrap();
    let z_hip = t.z[hip];
    let up = z_hip - TORSO_REF;
    let top = t.z[t.z.len() - 1];
    let mut rows: Vec<[f64; 4]> = vec![
        [z_hip - 0.092, 0.040, -0.056, 0.030],
        [z_hip - 0.070, 0.062, -0.071, 0.038],
        [z_hip - 0.045, 0.082, -0.083, 0.046],
        [z_hip - 0.020, 0.0985, -0.094, 0.052],
    ];
    rows.extend((0..t.z.len()).filter(|&i| t.z[i] >= z_hip - 1e-9).map(|i| [t.z[i], t.width[i] / 2.0, t.front[i], t.back[i]]));
    // the shoulder joint must sit inside the torso (the cuts leave the arms out): a fuller trapezius and deltoid line
    let joint = shape.at("arm.L").z;
    let line = Pchip::new(
        vec![joint - 0.040, joint - 0.020, joint, joint + 0.019, joint + 0.0255, joint + 0.032, top],
        vec![0.0838, 0.0805, 0.0735, 0.0600, 0.0470, 0.0345, rows[rows.len() - 1][1]],
    );
    for r in rows.iter_mut().filter(|r| r[0] >= joint - 0.040) {
        r[1] = r[1].max(line.at(r[0]));
    }
    // the bust's upper edge retreats gradually instead of in one step
    for _ in 0..2 {
        let (first, last) = (rows[0][2], rows[rows.len() - 1][2]);
        let front: Vec<f64> = [first; 2].into_iter().chain(rows.iter().map(|r| r[2])).chain([last; 2]).collect();
        let soft = convolve(&front, &[1.0, 2.0, 3.0, 2.0, 1.0].map(|k| k / 9.0), Mode::Valid);
        for (r, soft) in rows.iter_mut().zip(soft).filter(|(r, _)| r[0] > up + 0.97 && r[0] < top - 0.05) {
            r[2] = soft;
        }
    }
    let extra = [0.0045, 0.0105, 0.0295, 0.0495, 0.068].map(|d| top - d);
    let mut z: Vec<f64> = rows.iter().map(|r| r[0]).chain(extra).map(|z| round(z, 6)).collect();
    z.sort_by(f64::total_cmp);
    z.dedup();
    let column = |i: usize| Pchip::new(rows.iter().map(|r| r[0]).collect(), rows.iter().map(|r| r[i]).collect());
    let (width, front, back) = (column(1), column(2), column(3));
    z.into_iter()
        .map(|z| Row { z, half_width: width.at(z), front: front.at(z), back: back.at(z) })
        .collect()
}

/// The ellipse the head is built on.
pub fn neck_seam(shape: &Shape) -> Seam {
    let r = *torso_rows(shape).last().unwrap();
    Seam { z: r.z, center: DVec2::new(0.0, 0.5 * (r.front + r.back)), rx: r.half_width, ry: 0.5 * (r.back - r.front) }
}

/// Her left leg's centre line: hip, knee, down the shin past the ankle, a rounded bend, then forward over the foot.
pub fn leg_path(shape: &Shape) -> Chain {
    let f = &shape.foot;
    let [hip, knee, ankle, ball, toe] = ["leg.L", "knee.L", "ankle.L", "toe.L", "toe_end.L"].map(|n| shape.at(n));
    let y_toe = f.shoe_y[1] - 0.008 - f.length;
    let r = f.bend_radius;
    let corner = dvec3(ankle.x, ankle.y + 0.001, f.path_z + r);
    let over_ball = dvec3(ball.x, ball.y, 0.5 * (f.path_z + ball.z));
    let front = dvec3(toe.x, y_toe + 0.016, f.inner_floor_z + 0.0215);
    Chain::new(fillet(&[hip, knee, corner, over_ball, front], &[0.0, 0.0, r, 0.05, 0.0], 0.003), 0.0)
}

/// Her left arm's: shoulder, elbow, wrist, then on along the hand; and the lengths of the upper arm and the forearm.
pub fn arm_path(shape: &Shape) -> (Chain, f64, f64) {
    let [arm, elbow, wrist] = ["arm.L", "elbow.L", "wrist.L"].map(|n| shape.at(n));
    let path = Chain::new(vec![arm, elbow, wrist, wrist + shape.placed.frame[0] * 0.04], 0.035);
    (path, elbow.distance(arm), wrist.distance(elbow))
}

/// The left hand's axes: along it (the forearm's direction turned `bend` degrees towards the floor), across it towards the
/// little finger (backwards at rest), out of the palm.
pub fn hand_frame(land: &Landmarks, bend: f64) -> Result<[DVec3; 3]> {
    let at = |n| mk_model_core::skeleton::landmark(land, n);
    let f = unit(at("wrist.L")? - at("elbow.L")?);
    let d = crate::geom::across(-DVec3::Z, f);
    let b = bend.to_radians();
    let a = unit(b.cos() * f + b.sin() * d);
    let r = crate::geom::across(DVec3::Y, a);
    Ok([a, r, -a.cross(r)])
}
