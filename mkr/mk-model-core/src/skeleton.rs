//! The MMD standard and semi-standard skeleton, built from landmarks.
//!
//! [`Landmarks`] maps semantic names (`mk_base::bonemap`) to the HEAD position of that bone in model space. Sided names
//! carry `.L` / `.R`; give one side and the other is mirrored. Required (per side for sided ones):
//!
//! ```text
//! upper_body  neck  head  head_tip          (head_tip = top of the skull: the tail of 頭)
//! shoulder.L  arm.L  elbow.L  wrist.L       (arm = the shoulder joint, 腕)
//! leg.L  knee.L  ankle.L  toe.L             (leg = the hip joint, 足; toe = where つま先 sits)
//! thumb0..2.L thumb_tip.L  index1..3 / index_tip,  middle..  ring..  little..      (unless `fingers` is off)
//! ```
//!
//! The optional ones and what they default to are in [`complete`]. IK limits are written as PMXEditor shows them: the knee
//! bends about x between -180 and -0.5 degrees. The hierarchy is the modern MMD layout (全ての親 > センター > グルーブ > 腰 >
//! 上半身 > 上半身2 > 首 > 頭, 下半身 under 腰, arms through the twist bones so IK on the wrist can twist them, fingers under
//! 手首, 足ＩＫ under 全ての親 with つま先ＩＫ under it).

use crate::part::{Bone, Grant, Ik, IkLink};
use anyhow::{Result, anyhow, bail};
use glam::{DVec3, dvec3};
use mk_base::bonemap;
use mk_base::table::Table;
use mk_geo::geo::unit;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Semantic name -> position.
pub type Landmarks = BTreeMap<String, DVec3>;

pub const SIDES: [(char, &str); 2] = [('L', "左"), ('R', "右")];
pub const FINGERS: [&str; 5] = ["thumb", "index", "middle", "ring", "little"];
const FINGER_JP: [&str; 5] = ["親指", "人指", "中指", "薬指", "小指"];
const FINGER_EN: [&str; 5] = ["thumb", "fore", "middle", "third", "little"];
const DIGITS: [&str; 4] = ["０", "１", "２", "３"];
const FORWARD: DVec3 = dvec3(0.0, -1.0, 0.0);
const KNEE_LIMIT: [[f64; 3]; 2] = [[-180.0, 0.0, 0.0], [-0.5, 0.0, 0.0]];
const ARM_JOINTS: [&str; 4] = ["shoulder", "arm", "elbow", "wrist"];
const LEG_JOINTS: [&str; 4] = ["leg", "knee", "ankle", "toe"];
/// Where the granted twist bones sit along the bone, and how much of the twist each takes.
const SPLIT: [(f64, f64); 3] = [(0.30, 0.25), (0.52, 0.50), (0.74, 0.75)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Twist {
    /// 腕捩 and 手捩 with fixed axes.
    Standard,
    /// The same, and three granted bones along each.
    Split,
    None,
}

/// `[body.skeleton]`.
#[derive(Clone, Debug)]
pub struct Opts {
    pub groove: bool,
    pub waist: bool,
    pub upper_body2: bool,
    /// 両目 左目 右目; None: when the landmarks have an eye.
    pub eyes: Option<bool>,
    /// 肩P and 肩C.
    pub shoulder_p: bool,
    pub twist: Twist,
    pub fingers: bool,
    pub toes: bool,
    pub leg_ik: bool,
    pub ik_loops: u32,
    pub toe_ik_loops: u32,
    /// Degrees an iteration.
    pub ik_angle: f64,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            groove: true, waist: true, upper_body2: true, eyes: None, shoulder_p: false, twist: Twist::Standard, fingers: true,
            toes: true, leg_ik: true, ik_loops: 50, toe_ik_loops: 10, ik_angle: 114.5916,
        }
    }
}

impl Opts {
    pub fn read(t: &Table) -> Result<Opts> {
        const KNOWN: [&str; 12] = [
            "eyes", "fingers", "groove", "ik_angle", "ik_loops", "leg_ik", "shoulder_p", "toe_ik_loops", "toes", "twist",
            "upper_body2", "waist",
        ];
        let unknown: Vec<_> = t.tab().keys().filter(|k| !KNOWN.contains(&k.as_str())).collect();
        if !unknown.is_empty() {
            bail!("unknown skeleton options {} (known: {})", mk_base::pyjson::sorted(&unknown), mk_base::pyjson::sorted(&KNOWN));
        }
        let d = Opts::default();
        Ok(Opts {
            groove: t.bool("groove", d.groove)?,
            waist: t.bool("waist", d.waist)?,
            upper_body2: t.bool("upper_body2", d.upper_body2)?,
            eyes: if t.has("eyes") { Some(t.bool("eyes", false)?) } else { None },
            shoulder_p: t.bool("shoulder_p", d.shoulder_p)?,
            twist: match t.str("twist", "standard")? {
                "standard" => Twist::Standard,
                "split" => Twist::Split,
                "none" => Twist::None,
                _ => bail!("twist must be 'standard', 'split' or 'none'"),
            },
            fingers: t.bool("fingers", d.fingers)?,
            toes: t.bool("toes", d.toes)?,
            leg_ik: t.bool("leg_ik", d.leg_ik)?,
            ik_loops: t.int_in("ik_loops", d.ik_loops as i64, 0, 1 << 20)? as u32,
            toe_ik_loops: t.int_in("toe_ik_loops", d.toe_ik_loops as i64, 0, 1 << 20)? as u32,
            ik_angle: t.f64("ik_angle", d.ik_angle)?,
        })
    }
}

/// A finger's joints from its root to its tip: thumb0 thumb1 thumb2 thumb_tip; index1 index2 index3 index_tip.
pub fn finger_joint_names(finger: &str) -> [String; 4] {
    let first = (finger != "thumb") as usize;
    std::array::from_fn(|i| if i < 3 { format!("{finger}{}", first + i) } else { format!("{finger}_tip") })
}

/// The names [`standard_bones`] cannot do without: the central ones and the left side.
pub fn required_landmarks(o: &Opts) -> Vec<String> {
    let mut names: Vec<String> = ["upper_body", "neck", "head", "head_tip"].map(String::from).into();
    names.extend(ARM_JOINTS.iter().chain(&LEG_JOINTS).map(|j| format!("{j}.L")));
    if o.fingers {
        names.extend(FINGERS.iter().flat_map(|f| finger_joint_names(f)).map(|j| j + ".L"));
    }
    names
}

pub fn mirror(p: DVec3) -> DVec3 {
    dvec3(-p.x, p.y, p.z)
}

/// The other side's name of a sided one.
fn twin(name: &str) -> Option<String> {
    let (stem, side) = name.rsplit_once('.')?;
    match side {
        "L" => Some(format!("{stem}.R")),
        "R" => Some(format!("{stem}.L")),
        _ => None,
    }
}

/// The size of the figure the lengths below were drawn for.
fn scale(l: &Landmarks) -> f64 {
    l["head_tip"].z / 1.7
}

/// The landmarks with the mirrored side and every optional one filled in.
pub fn complete(landmarks: &Landmarks, o: &Opts) -> Result<Landmarks> {
    let mut l = landmarks.clone();
    for (k, v) in landmarks {
        if let Some(t) = twin(k) {
            l.entry(t).or_insert(mirror(*v));
        }
    }
    let need: BTreeSet<String> = required_landmarks(o)
        .into_iter()
        .flat_map(|n| twin(&n).into_iter().chain([n]))
        .filter(|n| !l.contains_key(n))
        .collect();
    if !need.is_empty() {
        bail!("missing landmarks: {}", mk_base::pyjson::sorted(&need));
    }
    let s = scale(&l);
    let up = |z: f64| dvec3(0.0, 0.0, z);
    let mut or = |name: &str, v: &dyn Fn(&Landmarks) -> DVec3| {
        if !l.contains_key(name) {
            let v = v(&l);
            l.insert(name.to_owned(), v);
        }
    };
    or("root", &|_| DVec3::ZERO);
    // 下半身's head: the pelvis pivot, which the pose stage tilts the pelvis about
    or("lower_body", &|l| l["upper_body"]);
    or("center", &|l| l["lower_body"] - up(0.04 * s));
    or("groove", &|l| l["center"] + up(0.015 * s));
    or("waist", &|l| l["upper_body"]);
    or("upper_body2", &|l| l["upper_body"] + 0.30 * (l["neck"] - l["upper_body"]));
    for (side, _) in SIDES {
        let at = |n: &str| format!("{n}.{side}");
        let along = |a: &str, b: &str| {
            let (a, b) = (at(a), at(b));
            move |l: &Landmarks| l[&a] + 0.6 * (l[&b] - l[&a])
        };
        or(&at("arm_twist"), &along("arm", "elbow"));
        or(&at("wrist_twist"), &along("elbow", "wrist"));
        // at the ankle, so the rest pose solves with no error
        or(&at("leg_ik"), &|l| l[&at("ankle")]);
        or(&at("toe_ik"), &|l| l[&at("toe")]);
        or(&at("shoulder_p"), &|l| l[&at("shoulder")]);
        or(&at("toe_end"), &|l| l[&at("toe")] + dvec3(0.0, -0.03 * s, 0.0));
    }
    let given = l.contains_key("eye.L");
    if o.eyes.unwrap_or(given) {
        if !given {
            bail!("opts eyes=True needs the landmark eye.L (or eye.R)");
        }
        let mid = (l["eye.L"] + l["eye.R"]) / 2.0;
        l.entry("eyes".into()).or_insert(mid + dvec3(0.0, -0.06 * s, 0.19 * s));
    }
    Ok(l)
}

/// MMD's own axes of an arm or finger bone: x along it, z the model's forward direction made perpendicular to x (up when
/// the bone points forward). The same rule on both sides, as standard models do.
pub fn local_axes(head: DVec3, child: DVec3) -> [DVec3; 2] {
    let x = unit(child - head);
    let mut z = FORWARD - FORWARD.dot(x) * x;
    if z.length() < 1e-6 {
        z = DVec3::Z - x.z * x;
    }
    [x, unit(z)]
}

/// Where a new bone points.
enum Tail {
    At(DVec3),
    Bone(String),
}

fn bone(name: String, name_en: String, parent: &str, head: DVec3, tail: Tail) -> Bone {
    let (tail, tail_bone) = match tail {
        Tail::At(p) => (Some(p), String::new()),
        Tail::Bone(b) => (None, b),
    };
    Bone { name, name_en, parent: parent.to_owned(), head, tail, tail_bone, ..Default::default() }
}

/// The standard skeleton, parents first.
pub fn standard_bones(landmarks: &Landmarks, o: &Opts) -> Result<Vec<Bone>> {
    let l = complete(landmarks, o)?;
    let s = scale(&l);
    let up = |z: f64| dvec3(0.0, 0.0, z);
    let to = |b: &str| Tail::Bone(b.to_owned());
    let mut out: Vec<Bone> = Vec::with_capacity(96);

    // ---- trunk
    let hidden = |b: Bone| Bone { deform: false, ..b };
    let master = bone("全ての親".into(), "master".into(), "", l["root"], Tail::At(l["root"] + up(0.08)));
    out.push(Bone { movable: true, ..hidden(master) });
    let center = bone("センター".into(), "center".into(), "全ての親", l["center"], Tail::At(l["center"] - up(0.08)));
    out.push(Bone { movable: true, ..hidden(center) });
    let mut spine = "センター";
    if o.groove {
        let b = bone("グルーブ".into(), "groove".into(), spine, l["groove"], Tail::At(l["groove"] + up(0.10)));
        out.push(Bone { movable: true, ..hidden(b) });
        spine = "グルーブ";
    }
    if o.waist {
        out.push(hidden(bone("腰".into(), "waist".into(), spine, l["waist"], Tail::At(l["waist"] + up(0.06)))));
        spine = "腰";
    }
    let chest = if o.upper_body2 { "上半身2" } else { "上半身" };
    out.push(bone("上半身".into(), "upper body".into(), spine, l["upper_body"], to(if o.upper_body2 { chest } else { "首" })));
    if o.upper_body2 {
        out.push(bone(chest.into(), "upper body2".into(), "上半身", l["upper_body2"], to("首")));
    }
    out.push(bone("首".into(), "neck".into(), chest, l["neck"], to("頭")));
    out.push(bone("頭".into(), "head".into(), "首", l["head"], Tail::At(l["head_tip"])));
    if let Some(&eyes) = l.get("eyes") {
        let mid = (l["eye.L"] + l["eye.R"]) / 2.0;
        let b = bone("両目".into(), "eyes".into(), "頭", eyes, Tail::At(mid + dvec3(0.0, -0.04 * s, 0.0)));
        out.push(Bone { movable: true, ..hidden(b) });
        for (side, jp) in SIDES {
            let e = l[&format!("eye.{side}")];
            let b = bone(format!("{jp}目"), format!("eye_{side}"), "頭", e, Tail::At(e + dvec3(0.0, -0.05 * s, 0.0)));
            out.push(Bone { layer: 2, grant: Some(turns_with("両目".into(), 1.0)), ..b });
        }
    }

    // ---- arms
    for (side, jp) in SIDES {
        let at = |n: &str| l[&format!("{n}.{side}")];
        let named = |n: &str| format!("{jp}{n}");
        let en = |n: &str| format!("{n}_{side}");
        let [sh, ar, el, wr] = ARM_JOINTS.map(at);
        let mut parent = chest.to_owned();
        let quiet = |b: Bone| Bone { visible: false, deform: false, ..b };
        if o.shoulder_p {
            out.push(quiet(bone(named("肩P"), en("shoulder P"), &parent, sh, Tail::At(sh + up(0.08 * s)))));
            parent = named("肩P");
        }
        out.push(bone(named("肩"), en("shoulder"), &parent, sh, Tail::Bone(named("腕"))));
        parent = named("肩");
        if o.shoulder_p {
            let b = quiet(bone(named("肩C"), en("shoulder C"), &parent, ar, Tail::At(ar + up(0.08 * s))));
            out.push(Bone { grant: Some(turns_with(named("肩P"), -1.0)), ..b });
            parent = named("肩C");
        }
        // a bone of the arm, and the twist bones that share its turn about its own length
        for (name, name_en, twist, twist_en, a, b, next) in [
            ("腕", "arm", "腕捩", "arm twist", ar, el, "ひじ"),
            ("ひじ", "elbow", "手捩", "wrist twist", el, wr, "手首"),
        ] {
            let limb = bone(named(name), en(name_en), &parent, a, Tail::Bone(named(next)));
            out.push(Bone { local: Some(local_axes(a, b)), ..limb });
            parent = named(name);
            if o.twist == Twist::None {
                continue;
            }
            let head = at(if name == "腕" { "arm_twist" } else { "wrist_twist" });
            let b1 = bone(named(twist), en(twist_en), &parent, head, Tail::Bone(named(next)));
            out.push(Bone { fixed_axis: Some(unit(b - a)), ..b1 });
            if o.twist == Twist::Split {
                for (i, (along, ratio)) in SPLIT.into_iter().enumerate() {
                    let p = a + along * (b - a);
                    let b = bone(named(&format!("{twist}{}", i + 1)), en(&format!("{twist_en}{}", i + 1)), &parent, p, Tail::At(p + up(0.05 * s)));
                    out.push(Bone { visible: false, grant: Some(turns_with(named(twist), ratio)), ..b });
                }
            }
            parent = named(twist);
        }
        if !o.fingers {
            out.push(bone(named("手首"), en("wrist"), &parent, wr, Tail::At(wr + unit(wr - el) * 0.08 * s)));
            continue;
        }
        let hand = bone(named("手首"), en("wrist"), &parent, wr, Tail::Bone(named("中指１")));
        out.push(Bone { local: Some(local_axes(wr, at("middle1"))), ..hand });
        for (f, finger) in FINGERS.into_iter().enumerate() {
            let p = finger_joint_names(finger).map(|j| at(&j));
            let first = (finger != "thumb") as usize;
            let name = |i: usize| named(FINGER_JP[f]) + if i < 3 { DIGITS[first + i] } else { "先" };
            let mut parent = named("手首");
            for i in 0..3 {
                let b = bone(name(i), en(&format!("{}{}", FINGER_EN[f], first + i)), &parent, p[i], Tail::Bone(name(i + 1)));
                out.push(Bone { local: Some(local_axes(p[i], p[i + 1])), ..b });
                parent = name(i);
            }
            let end = Tail::At(p[3] + unit(p[3] - p[2]) * 0.015 * s);
            out.push(quiet(bone(name(3), en(&format!("{} tip", FINGER_EN[f])), &parent, p[3], end)));
        }
    }

    // ---- legs
    let pelvis = Tail::At((l["leg.L"] + l["leg.R"]) / 2.0);
    out.push(bone("下半身".into(), "lower body".into(), spine, l["lower_body"], pelvis));
    for (side, jp) in SIDES {
        let [leg, knee, ankle, toe] = LEG_JOINTS.map(|n| l[&format!("{n}.{side}")]);
        let named = |n: &str| format!("{jp}{n}");
        let en = |n: &str| format!("{n}_{side}");
        out.push(bone(named("足"), en("leg"), "下半身", leg, Tail::Bone(named("ひざ"))));
        out.push(bone(named("ひざ"), en("knee"), &named("足"), knee, Tail::Bone(named("足首"))));
        let foot = if o.toes { Tail::Bone(named("つま先")) } else { Tail::At(toe) };
        out.push(bone(named("足首"), en("ankle"), &named("ひざ"), ankle, foot));
        if o.toes {
            let b = bone(named("つま先"), en("toe"), &named("足首"), toe, Tail::At(l[&format!("toe_end.{side}")]));
            out.push(Bone { visible: false, ..hidden(b) });
        }
    }
    for (side, jp) in SIDES.into_iter().filter(|_| o.leg_ik) {
        let named = |n: &str| format!("{jp}{n}");
        let (ik, tik) = (l[&format!("leg_ik.{side}")], l[&format!("toe_ik.{side}")]);
        let tail = if o.toes { Tail::Bone(named("つま先ＩＫ")) } else { Tail::At(ik + dvec3(0.0, -0.08 * s, 0.0)) };
        let b = bone(named("足ＩＫ"), format!("leg IK_{side}"), "全ての親", ik, tail);
        let chain = vec![IkLink { bone: named("ひざ"), limit: Some(KNEE_LIMIT) }, IkLink { bone: named("足"), limit: None }];
        let solve = Ik { target: named("足首"), iterations: o.ik_loops, angle: o.ik_angle, chain };
        out.push(Bone { movable: true, ik: Some(solve), ..hidden(b) });
        if o.toes {
            let b = bone(named("つま先ＩＫ"), format!("toe IK_{side}"), &named("足ＩＫ"), tik, Tail::At(tik + up(0.08)));
            let chain = vec![IkLink { bone: named("足首"), limit: None }];
            let solve = Ik { target: named("つま先"), iterations: o.toe_ik_loops, angle: o.ik_angle, chain };
            out.push(Bone { movable: true, layer: 1, ik: Some(solve), ..hidden(b) });
        }
    }

    let sem: HashMap<String, String> =
        bonemap::build_map(out.iter().map(|b| (b.name.as_str(), b.name.as_str()))).into_iter().map(|(s, b)| (b, s)).collect();
    for b in &mut out {
        b.semantic = sem.get(&b.name).cloned().unwrap_or_default();
    }
    Ok(out)
}

fn turns_with(parent: String, ratio: f64) -> Grant {
    Grant { parent, rotate: true, translate: false, ratio }
}

/// The display frames of the standard bones there are ("Root" and "表情" are the assembler's).
pub fn standard_frames(bones: &[Bone]) -> Vec<(String, Vec<String>)> {
    let has = |n: &String| bones.iter().any(|b| b.name == *n);
    let pick = |names: &[&str]| -> Vec<String> { names.iter().map(|n| n.to_string()).filter(has).collect() };
    let sided = |stems: &[&str]| -> Vec<String> {
        SIDES.iter().flat_map(|(_, jp)| stems.iter().map(move |k| format!("{jp}{k}"))).filter(has).collect()
    };
    let finger = |n: &str| SIDES.iter().any(|(_, jp)| FINGER_JP.iter().any(|f| n.contains(&format!("{jp}{f}"))));
    let fingers = bones.iter().filter(|b| finger(&b.name) && !b.name.ends_with('先')).map(|b| b.name.clone()).collect();
    [
        ("ＩＫ", sided(&["足ＩＫ", "つま先ＩＫ"])),
        ("体(上)", pick(&["センター", "グルーブ", "腰", "上半身", "上半身2", "首", "頭", "両目", "左目", "右目"])),
        ("体(下)", pick(&["下半身"])),
        ("腕", sided(&["肩P", "肩", "肩C", "腕", "腕捩", "ひじ", "手捩", "手首"])),
        ("指", fingers),
        ("足", sided(&["足", "ひざ", "足首", "つま先"])),
    ]
    .into_iter()
    .filter(|(_, b): &(_, Vec<String>)| !b.is_empty())
    .map(|(k, b)| (k.to_owned(), b))
    .collect()
}

/// A landmark by name, or an error that says it is missing.
pub fn landmark(l: &Landmarks, name: &str) -> Result<DVec3> {
    l.get(name).copied().ok_or_else(|| anyhow!("missing landmarks: ['{name}']"))
}
