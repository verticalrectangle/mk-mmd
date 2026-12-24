//! The armature a PMX's bones become (found from recorded parts of crafted files):
//!
//! - names: a bone is first named as the file has it (63 bytes, `.001` for a name taken), then 左 or 右 in it becomes
//!   `.L` or `.R` at its end;
//! - a tail nearer than a millimetre makes a tip: 8 cm up, or along the fixed axis;
//! - rolls: 0, but a bone with local axes, or an arm's or finger's by its name, turns its Z to an axis of its own
//!   (1,316 recorded arm bones of 34 files: every one to the bit);
//! - a granted turn or move is a Transformation constraint reading a hidden shadow bone at the granting bone (which
//!   copies a dummy bone riding it), or the granting bone itself where the two bones' axes agree;
//! - an IK bone's chain ends at its first link; limits are the links' own while no other chain has them, else muted
//!   constraints of the IK bone (`mmd_ik_limit_custom<i>`).

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;
use std::sync::LazyLock;

use glam::{DMat3, DVec3, Mat3, Vec3};
use mkr_rig::scene::{Bag, Bone as RestBone, BoneCollection, Props, Val};

use super::{mesh, other, settled};
use crate::pmx::{self, Item, Model, Tail};

/// A tail nearer than this is none (metres).
const SHORT: f64 = 0.001;
/// How long a bone without a tail is drawn.
const TIP: f32 = 0.08;
/// The bones of an arm that turn their Z to the front by their names, each side's; a finger's do by any name with the
/// finger's in it.
const ARM: [&str; 8] = ["肩", "腕", "ひじ", "手首", "腕捩", "手捩", "肩P", "ダミー"];
const FINGERS: [&str; 5] = ["親指", "人指", "中指", "薬指", "小指"];

fn turns_to_front(name: &str) -> bool {
    FINGERS.iter().any(|f| name.contains(f)) || name.strip_prefix(['左', '右']).is_some_and(|n| ARM.contains(&n))
}

/// A constraint of a pose bone: its template (`data/importer.json`), what it changes of it, and where it reads.
#[derive(Debug, Clone)]
pub struct Con {
    pub template: &'static str,
    pub name: String,
    /// The bone it reads, of the dummy armature with `dummy`.
    pub subtarget: String,
    pub dummy: bool,
    pub set: Vec<(&'static str, Val)>,
}

/// A pose bone's own values.
#[derive(Debug, Clone)]
pub struct PoseRecord {
    pub ik_limit: Option<([f64; 3], [f64; 3])>,
    pub constraints: Vec<Con>,
    pub mmd: Props,
}

/// One armature: rest bones and pose records in Blender's order (a bone, then its children's trees).
pub struct Rig {
    pub bones: Vec<RestBone>,
    pub pose: Vec<PoseRecord>,
    pub collections: Vec<BoneCollection>,
    /// The bone name of each bone of the file.
    pub names: Vec<String>,
    /// The rest axes (columns) of each bone of the file.
    pub axes: Vec<DMat3>,
}

/// `name` cut to what Blender keeps, `.001` and on for one that is taken.
pub fn unique(name: &str, taken: &mut HashSet<String>) -> String {
    let name = cut(name, 63);
    if taken.insert(name.to_string()) {
        return name.to_string();
    }
    let (base, from) = match name.rsplit_once('.') {
        Some((b, d)) if !d.is_empty() && d.bytes().all(|c| c.is_ascii_digit()) => (b, d.parse::<u32>().unwrap_or(0) + 1),
        _ => (name, 1),
    };
    let mut i = from;
    loop {
        let end = format!(".{i:03}");
        let new = format!("{}{end}", cut(base, 63 - end.len()));
        if taken.insert(new.clone()) {
            return new;
        }
        i += 1;
    }
}

fn cut(s: &str, bytes: usize) -> &str {
    let mut n = s.len().min(bytes);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    &s[..n]
}

/// The Japanese side in a name as Blender's.
fn sided(name: &str) -> String {
    let mut s = name.to_string();
    for (side, end) in [('左', ".L"), ('右', ".R")] {
        if let Some(i) = s.rfind(side) {
            s.replace_range(i..i + side.len_utf8(), "");
            s.push_str(end);
        }
    }
    s
}

/// Each bone's name as it is first made, and at last.
fn names(bones: &[pmx::Bone]) -> (Vec<String>, Vec<String>) {
    let mut taken = HashSet::new();
    let first: Vec<String> =
        bones.iter().map(|b| unique(if b.name.is_empty() { "Bone" } else { &b.name }, &mut taken)).collect();
    let mut names = first.clone();
    for n in &mut names {
        let s = sided(n);
        if s != *n {
            taken.remove(n);
            *n = unique(&s, &mut taken);
        }
    }
    (first, names)
}

/// The rest rotation of a bone along `d` with no roll.
pub fn along(d: DVec3) -> DMat3 {
    let DVec3 { x, y, z } = d;
    let side = x * x + z * z;
    if y < 0.0 && side <= 2.5e-4 * 2.5e-4 {
        return DMat3::from_cols(-DVec3::X, -DVec3::Y, DVec3::Z);
    }
    let t = if y < 0.0 { side / (1.0 - y) } else { 1.0 + y };
    DMat3::from_cols(DVec3::new(1.0 - x * x / t, -x, -x * z / t), d, DVec3::new(-x * z / t, -z, 1.0 - z * z / t))
}

fn dot32(a: Vec3, b: Vec3) -> f32 {
    a.x * b.x + a.y * b.y + a.z * b.z
}

fn cross32(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)
}

/// `v` over its length, zero for none.
fn unit32(v: Vec3) -> Vec3 {
    let l = dot32(v, v);
    if l > 1e-35 { v * (1.0 / l.sqrt()) } else { Vec3::ZERO }
}

/// The same with the length summed in 64 bits, as the importer's own vectors do.
fn unit64(v: Vec3) -> Vec3 {
    let l = v.as_dvec3().length_squared().sqrt();
    if l > 0.0 { v * (1.0 / l as f32) } else { v }
}

/// The angle between two unit vectors, by the chord between them (zero vectors make one of 60 degrees).
fn chord_angle(a: Vec3, b: Vec3) -> f32 {
    let half = |v: Vec3| (dot32(v, v).sqrt() / 2.0).min(1.0).asin();
    if dot32(a, b) >= 0.0 { 2.0 * half(b - a) } else { std::f32::consts::PI - 2.0 * half(-b - a) }
}

/// The roll that turns the Z axis of a bone along `v` to `z`.
fn roll_to(v: Vec3, z: Vec3) -> f32 {
    let y = unit32(v);
    let flat = z - y * dot32(z, y);
    let from = along32(y.to_array()).z_axis;
    let roll = chord_angle(unit32(flat), unit32(from));
    if dot32(cross32(from, flat), y) < 0.0 { -roll } else { roll }
}

/// The axis a bone along `v` turns its Z to, of the axes its file gives it: the one after the axis it lies along.
fn near_axis(v: Vec3, x: [f32; 3], z: [f32; 3]) -> Vec3 {
    let (x, z) = (unit64(x.into()), unit64(z.into()));
    let across = unit64(cross32(z, x));
    let axes = [x, across, unit64(cross32(x, across))];
    let dots = axes.map(|a| v.as_dvec3().dot(a.as_dvec3()));
    let mut i = 0;
    for k in 1..3 {
        if dots[k].abs() > dots[i].abs() {
            i = k;
        }
    }
    axes[if dots[i] >= 0.0 { (i + 1) % 3 } else { (i + 2) % 3 }]
}

/// The axis an arm's or finger's bone turns its Z to: level, square to the bone. The importer lays a third point beside
/// the tail, as far as the bone is long, and takes its axes from the three; the rounding of that point where it stands
/// (not of a direction) shows in a short bone's roll, a millionth of a turn.
fn front(head: Vec3, tail: Vec3) -> Vec3 {
    let to = tail - head;
    let y = unit64(to);
    let d = to.as_dvec3();
    let level = d.x.hypot(d.z);
    let beside = if level > 0.0 { DVec3::new(-d.z / level, 0.0, d.x / level) * d.length() } else { DVec3::ZERO };
    let x = unit64((tail.as_dvec3() + beside).as_vec3() - head);
    near_axis(to, y.to_array(), cross32(y, x).to_array())
}

fn v3(p: [f32; 3]) -> DVec3 {
    DVec3::from_array(p.map(f64::from))
}

/// A rest bone being made.
struct Edit {
    name: String,
    parent: Option<usize>,
    head: DVec3,
    tail: DVec3,
    /// Its turn about its own length, as the importer sets it.
    roll: f32,
    deform: bool,
    hide: bool,
    /// The bone of the file it is.
    file: Option<usize>,
}

pub fn build(model: &Model) -> Rig {
    let bones = &model.bones;
    let (first, names) = names(bones);
    let mut edits: Vec<Edit> = Vec::with_capacity(bones.len() + 32);
    let at = |b: &pmx::Bone| v3(mesh::place(b.pos));
    let ends = chain_ends(bones);
    let mut tips = Vec::with_capacity(bones.len());
    for (i, b) in bones.iter().enumerate() {
        let head = at(b);
        let mut tail = match b.tail {
            Tail::Offset(o) => v3({
                let (h, o) = (mesh::place(b.pos), mesh::place(o));
                [h[0] + o[0], h[1] + o[1], h[2] + o[2]]
            }),
            Tail::Bone(t) => bones.get(t as usize).map_or(head, at),
        };
        let tip = (tail - head).length() < SHORT;
        let fixed = b.fixed_axis.map_or(Vec3::ZERO, |a| unit64(mesh::turn(a).into()));
        if tip {
            let up = if fixed == Vec3::ZERO { Vec3::Z } else { fixed };
            tail = match ends.get(&i).map(|&t| at(&bones[t])).filter(|t| (*t - head).length() >= SHORT) {
                Some(t) => t,
                None => (head.as_vec3() + up * TIP).as_dvec3(),
            };
        }
        tips.push(tip);
        let to = (tail - head).as_vec3();
        let roll = if let Some((x, z)) = b.local_axes {
            roll_to(to, near_axis(to, mesh::turn(x), mesh::turn(z)))
        } else if turns_to_front(&b.name) {
            roll_to(to, front(head.as_vec3(), tail.as_vec3()))
        } else {
            0.0
        };
        edits.push(Edit {
            name: names[i].clone(),
            parent: (b.parent >= 0 && b.parent as usize != i).then_some(b.parent as usize),
            head,
            tail,
            roll,
            deform: true,
            hide: !b.visible,
            file: Some(i),
        });
    }
    let order = tree(&edits);
    let axes: Vec<DMat3> = rests(&edits, &order).iter().map(|r| r.arm.as_dmat3()).collect();
    let mut cons: Vec<Vec<Con>> = vec![Vec::new(); bones.len()];
    let mut limits: Vec<Option<([f64; 3], [f64; 3])>> = vec![None; bones.len()];
    let mut angle = vec![1.0f32; bones.len()];
    chains(bones, &names, &axes, &mut cons, &mut limits, &mut angle);

    // the bones that carry grants, in the armature's order
    let (mut helpers, mut shadow_names, mut dummy_names) = (Vec::new(), Vec::new(), Vec::new());
    for &i in &order {
        let Some(g) = bones[i].grant.as_ref().filter(|g| g.ratio != 0.0) else { continue };
        let Some(t) = usize::try_from(g.parent).ok().filter(|t| *t < bones.len()) else { continue };
        let same = axes[i].x_axis.dot(axes[t].x_axis) > 0.99 && axes[i].y_axis.dot(axes[t].y_axis) > 0.99;
        let from = if same { names[t].clone() } else { format!("_shadow_{}", names[i]) };
        if !same {
            let tail = ((edits[t].head.as_vec3() + edits[i].tail.as_vec3()) - edits[i].head.as_vec3()).as_dvec3();
            let edit = |name: String, parent| Edit {
                name,
                parent,
                head: edits[t].head,
                tail,
                roll: edits[i].roll,
                deform: false,
                hide: false,
                file: None,
            };
            let dummy = format!("_dummy_{}", names[i]);
            helpers.push(edit(from.clone(), edits[t].parent));
            helpers.push(edit(dummy.clone(), Some(t)));
            shadow_names.push(from.clone());
            dummy_names.push(dummy);
        }
        let order = if g.ratio < 0.0 { "ZYX" } else { "XYZ" };
        let turn = (g.ratio as f64 * PI) as f32 as f64;
        let shift = (g.ratio as f64 * 100.0) as f32 as f64;
        let con = |template: &'static str, set: Vec<(&'static str, Val)>| Con {
            template,
            name: template.into(),
            subtarget: from.clone(),
            dummy: false,
            set,
        };
        if g.rotate {
            let mut set = vec![("from_rotation_mode", Val::from(order))];
            set.extend(["to_min_x_rot", "to_min_y_rot", "to_min_z_rot"].map(|k| (k, Val::from(-turn))));
            set.extend(["to_max_x_rot", "to_max_y_rot", "to_max_z_rot"].map(|k| (k, Val::from(turn))));
            cons[i].push(con("mmd_additional_rotation", set));
        }
        if g.shift {
            let mut set = vec![("from_rotation_mode", Val::from(order))];
            set.extend(["to_min_x", "to_min_y", "to_min_z"].map(|k| (k, Val::from(-shift))));
            set.extend(["to_max_x", "to_max_y", "to_max_z"].map(|k| (k, Val::from(shift))));
            cons[i].push(con("mmd_additional_location", set));
        }
    }
    // the new bones come after the others under one parent
    let mut all: Vec<Edit> = edits;
    all.extend(helpers);

    let order = tree(&all);
    let rests = rests(&all, &order);
    let mut rest = Vec::with_capacity(all.len());
    let mut pose = Vec::with_capacity(all.len());
    let numbers = numbers(bones);
    let named = |t: i32| match usize::try_from(t).ok().filter(|t| *t < bones.len()) {
        Some(t) => (names[t].clone(), numbers[t]),
        None => (String::new(), t),
    };
    for &i in &order {
        rest.push(rest_bone(&all, &rests, i));
        let e = &all[i];
        pose.push(match e.file {
            Some(k) => PoseRecord {
                ik_limit: limits[k],
                constraints: std::mem::take(&mut cons[k]),
                mmd: mmd_bone(&bones[k], numbers[k], &first[k], &named, tips[k], angle[k]),
            },
            None => PoseRecord {
                ik_limit: None,
                constraints: match e.name.strip_prefix("_shadow_") {
                    Some(n) => vec![Con {
                        template: "mmd_tools_at_dummy",
                        name: "mmd_tools_at_dummy".into(),
                        subtarget: format!("_dummy_{n}"),
                        dummy: false,
                        set: Vec::new(),
                    }],
                    None => Vec::new(),
                },
                mmd: plain_mmd_bone(true),
            },
        });
    }
    let collections = collections(model, &names, &rest, &shadow_names, &dummy_names);
    Rig { bones: rest, pose, collections, names, axes }
}

/// The next bone down its IK chain of each link: where a link without a tail of its own points.
fn chain_ends(bones: &[pmx::Bone]) -> HashMap<usize, usize> {
    let mut out = HashMap::new();
    for ik in bones.iter().filter_map(|b| b.ik.as_ref()) {
        let mut next = ik.target;
        for l in &ik.links {
            if let (Ok(a), Ok(b)) = (usize::try_from(l.bone), usize::try_from(next))
                && a < bones.len()
                && b < bones.len()
                && bones[b].parent == l.bone
            {
                out.entry(a).or_insert(b);
            }
            next = l.bone;
        }
    }
    out
}

/// The bones in Blender's order: a bone, then its children's trees, siblings as they were made.
fn tree(edits: &[Edit]) -> Vec<usize> {
    let mut children = vec![Vec::new(); edits.len()];
    let mut todo = Vec::new();
    for (i, e) in edits.iter().enumerate() {
        match e.parent {
            Some(p) => children[p].push(i),
            None => todo.push(i),
        }
    }
    todo.reverse();
    let mut out = Vec::with_capacity(edits.len());
    while let Some(i) = todo.pop() {
        out.push(i);
        todo.extend(children[i].iter().rev());
    }
    out
}

/// The rest matrices Blender derives, in its 32-bit steps: a bone's own from its direction and roll in its parent's
/// space, then the armature's from its parent's. Where a bone nearly turns back on its parent the steps show (a few
/// millionths, passed on to its children), so these are its steps to the bit, found from recorded bones.
#[derive(Clone, Copy)]
struct Rest {
    head: [f32; 3],
    tail: [f32; 3],
    own: Mat3,
    arm: Mat3,
    /// Where the chain puts its head in the armature.
    at: Vec3,
    length: f32,
}

/// [`along`] in 32-bit steps, by its columns. The sign of a nothing counts: a bone laid straight back on its parent turns
/// by half a turn to the side the nothing is on.
fn along32([x, y, z]: [f32; 3]) -> Mat3 {
    let side = x * x + z * z;
    let mut t = 1.0 + y;
    if t <= 6.1e-3 {
        if side <= 2.5e-4 * 2.5e-4 {
            return Mat3::from_cols(Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, -1.0, 0.0), Vec3::Z);
        }
        t = 0.5 * side + 0.125 * side * side;
    }
    Mat3::from_cols(
        Vec3::new(1.0 - x * x / t, -x, -x * z / t),
        Vec3::new(x, y, z),
        Vec3::new(0.0 - x * z / t, -z, 1.0 - z * z / t),
    )
}

/// The axes of a bone along `v` turned by `roll` about it.
fn turned32(v: Vec3, roll: f32) -> Mat3 {
    let d = v * (1.0 / v.length());
    let (s, c) = roll.sin_cos();
    let k = 1.0 - c;
    let [x, y, z] = d.to_array();
    let r = Mat3::from_cols(
        Vec3::new(x * x * k + c, x * y * k + z * s, x * z * k - y * s),
        Vec3::new(x * y * k - z * s, y * y * k + c, y * z * k + x * s),
        Vec3::new(x * z * k + y * s, y * z * k - x * s, z * z * k + c),
    );
    r * along32([x, y, z])
}

/// The matrix of the cofactors of `m`, transposed: its inverse but for the determinant.
fn adjugate(m: Mat3) -> Mat3 {
    let [a, b, c] = [m.x_axis, m.y_axis, m.z_axis];
    let minor = |p: f32, q: f32, r: f32, s: f32| p * s - q * r;
    Mat3::from_cols(
        Vec3::new(minor(b.y, c.y, b.z, c.z), -minor(a.y, c.y, a.z, c.z), minor(a.y, b.y, a.z, b.z)),
        Vec3::new(minor(b.z, c.z, b.x, c.x), minor(a.x, c.x, a.z, c.z), -minor(a.x, b.x, a.z, b.z)),
        Vec3::new(minor(b.x, c.x, b.y, c.y), -minor(a.x, c.x, a.y, c.y), minor(a.x, b.x, a.y, b.y)),
    )
}

/// The inverse of a bone's wanted axes and of a finished bone's: the same but for the row or column the determinant is
/// summed along, which the last bit shows.
fn undo_wanted(m: Mat3) -> Mat3 {
    let a = adjugate(m);
    a * (1.0 / (m.x_axis.x * a.x_axis.x + m.y_axis.x * a.x_axis.y + m.z_axis.x * a.x_axis.z))
}

fn undo(m: Mat3) -> Mat3 {
    let a = adjugate(m);
    a * (1.0 / (m.z_axis.x * a.x_axis.z + m.z_axis.y * a.y_axis.z + m.z_axis.z * a.z_axis.z))
}

fn rests(all: &[Edit], order: &[usize]) -> Vec<Rest> {
    let at = |v: DVec3| v.as_vec3();
    let edit: Vec<Mat3> = all
        .iter()
        .map(|e| {
            turned32(at(e.tail) - at(e.head), e.roll)
        })
        .collect();
    let mut out = vec![Rest { head: [0.0; 3], tail: [0.0; 3], own: Mat3::IDENTITY, arm: Mat3::IDENTITY, at: Vec3::ZERO, length: 0.0 }; all.len()];
    for &i in order {
        let e = &all[i];
        out[i] = match e.parent {
            None => {
                let (head, tail) = (at(e.head), at(e.tail));
                let length = (tail - head).length();
                Rest { head: head.to_array(), tail: tail.to_array(), own: edit[i], arm: edit[i], at: head, length }
            }
            Some(p) => {
                let back = undo(out[p].arm);
                let (head, tail) = (back * (at(e.head) - at(all[p].tail)), back * (at(e.tail) - at(all[p].tail)));
                let v = tail - head;
                // the roll is what turns the bone, laid along `v` without one, to the axes it wants
                let laid = undo_wanted(edit[i]) * (out[p].arm * along32((v * (1.0 / v.length())).to_array()));
                let own = turned32(v, (-laid.z_axis.x).atan2(laid.z_axis.z));
                let (m, by) = (out[p].arm, head + Vec3::new(0.0, out[p].length, 0.0));
                let place = (m.x_axis * by.x + m.y_axis * by.y) + (m.z_axis * by.z + out[p].at);
                Rest { head: head.to_array(), tail: tail.to_array(), own, arm: m * own, at: place, length: v.length() }
            }
        };
    }
    out
}

fn rest_bone(all: &[Edit], rests: &[Rest], i: usize) -> RestBone {
    let (e, r) = (&all[i], &rests[i]);
    let rows = |m: Mat3| m.transpose().to_cols_array().map(f64::from);
    let a = rows(r.arm);
    let at = r.at.as_dvec3();
    RestBone {
        name: e.name.clone(),
        parent: e.parent.map(|p| all[p].name.clone()),
        head: r.head.map(f64::from),
        tail: r.tail.map(f64::from),
        head_local: e.head.to_array(),
        tail_local: e.tail.to_array(),
        length: r.length as f64,
        matrix: rows(r.own),
        matrix_local: [
            a[0], a[1], a[2], at.x, a[3], a[4], a[5], at.y, a[6], a[7], a[8], at.z, 0.0, 0.0, 0.0, 1.0,
        ],
        use_connect: false,
        use_inherit_rotation: true,
        inherit_scale: "FULL".into(),
        use_local_location: true,
        use_relative_parent: false,
        use_deform: e.deform,
        use_envelope_multiply: false,
        bbone_segments: 1,
        hide: e.hide,
        custom: Props::default(),
        custom_ranges: HashMap::new(),
        custom_defaults: Props::default(),
    }
}

/// The two bones an armature of the binding has, or any made for it: straight up, a metre long, at the origin.
pub fn upright(name: &str, parent: Option<&str>) -> RestBone {
    let along = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0];
    let own = if parent.is_some() { [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] } else { along };
    let (head, tail) = if parent.is_some() { ([0.0, -1.0, 0.0], [0.0; 3]) } else { ([0.0; 3], [0.0, 0.0, 1.0]) };
    RestBone {
        name: name.into(),
        parent: parent.map(Into::into),
        head,
        tail,
        head_local: [0.0; 3],
        tail_local: [0.0, 0.0, 1.0],
        length: 1.0,
        matrix: own,
        matrix_local: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        use_connect: false,
        use_inherit_rotation: true,
        inherit_scale: "FULL".into(),
        use_local_location: true,
        use_relative_parent: false,
        use_deform: false,
        use_envelope_multiply: false,
        bbone_segments: 1,
        hide: false,
        custom: Props::default(),
        custom_ranges: HashMap::new(),
        custom_defaults: Props::default(),
    }
}

/// The IK chains' constraints, limits and turning angles.
fn chains(
    bones: &[pmx::Bone],
    names: &[String],
    axes: &[DMat3],
    cons: &mut [Vec<Con>],
    limits: &mut [Option<([f64; 3], [f64; 3])>],
    angle: &mut [f32],
) {
    let n = bones.len();
    let mut held = vec![false; n]; // a target of a chain through its parents
    let mut linked = vec![false; n]; // a link of one
    for (i, b) in bones.iter().enumerate() {
        let Some(ik) = &b.ik else { continue };
        let Some(target) = usize::try_from(ik.target).ok().filter(|t| *t < n) else { continue };
        let links = match ik.links.first() {
            Some(l) if l.bone == ik.target => &ik.links[1..],
            _ => &ik.links[..],
        };
        if links.is_empty() || links.iter().any(|l| l.bone < 0 || l.bone as usize >= n) {
            continue;
        }
        let first = links[0].bone as usize;
        let own = bones[target].parent == links[0].bone;
        if own && links.windows(2).any(|w| bones[w[0].bone as usize].parent != w[1].bone) {
            continue; // the chain leaves its bones' parents: no IK
        }
        let plain = own && !held[target];
        let same = cons[first].iter().filter(|c| c.template == "IK").count();
        cons[first].push(Con {
            template: "IK",
            name: if same == 0 { "IK".into() } else { format!("IK.{same:03}") },
            subtarget: names[i].clone(),
            dummy: false,
            set: {
                let mut set = vec![("iterations", Val::from(ik.loops * 5)), ("chain_count", Val::from(links.len()))];
                if !own {
                    set.push(("pole_target", Val::from("armature"))); // its object, named when the part is made
                    set.push(("is_valid", Val::from(false)));
                }
                set
            },
        });
        let mut custom = Vec::new();
        for (k, l) in links.iter().enumerate() {
            let bone = l.bone as usize;
            let lim = l.limit.map(|(lo, hi)| turned(&axes[bone], lo, hi));
            if plain && !linked[bone] {
                linked[bone] = true;
                let Some((lo, hi)) = lim else { continue };
                let own = (lo.map(|x| x.clamp(-PI32, 0.0)), hi.map(|x| x.clamp(0.0, PI32)));
                limits[bone] = Some(own);
                let mut set = limit(lo, hi);
                for (k, key) in ["use_limit_x", "use_limit_y", "use_limit_z"].into_iter().enumerate() {
                    set.push((key, Val::from(own.0[k] != lo[k] || own.1[k] != hi[k])));
                }
                cons[bone].push(Con {
                    template: "mmd_ik_limit_override",
                    name: "mmd_ik_limit_override".into(),
                    subtarget: String::new(),
                    dummy: false,
                    set,
                });
            } else {
                let (lo, hi) = lim.unwrap_or_default();
                let mut set = limit(lo, hi);
                set.extend(["use_limit_x", "use_limit_y", "use_limit_z"].map(|key| (key, Val::from(lim.is_some()))));
                custom.push(Con {
                    template: "mmd_ik_limit_custom",
                    name: format!("mmd_ik_limit_custom{k}"),
                    subtarget: String::new(),
                    dummy: false,
                    set,
                });
            }
        }
        let (template, from) = if plain {
            held[target] = true;
            angle[first] = ik.angle;
            ("mmd_ik_target_override", first)
        } else {
            angle[i] = ik.angle;
            ("mmd_ik_target_custom", i)
        };
        cons[target].push(Con {
            template,
            name: template.into(),
            subtarget: names[from].clone(),
            dummy: false,
            set: Vec::new(),
        });
        cons[i].extend(custom);
    }
}

/// Half a turn as a 32-bit float.
const PI32: f64 = std::f32::consts::PI as f64;

fn limit(lo: [f64; 3], hi: [f64; 3]) -> Vec<(&'static str, Val)> {
    vec![
        ("min_x", Val::from(lo[0])),
        ("min_y", Val::from(lo[1])),
        ("min_z", Val::from(lo[2])),
        ("max_x", Val::from(hi[0])),
        ("max_y", Val::from(hi[1])),
        ("max_z", Val::from(hi[2])),
    ]
}

/// The limits about a bone's own axes: each of its axes takes the file's nearest one.
fn turned(axes: &DMat3, lo: [f32; 3], hi: [f32; 3]) -> ([f64; 3], [f64; 3]) {
    let mut m = [axes.x_axis, axes.y_axis, axes.z_axis].map(|a| [a.x, a.z, a.y]);
    let (mut from, mut sign) = ([0; 3], [0.0; 3]);
    for _ in 0..3 {
        let mut best = (0, 0);
        for r in 0..3 {
            for c in 0..3 {
                if m[r][c].abs() > m[best.0][best.1].abs() {
                    best = (r, c);
                }
            }
        }
        let (r, c) = best;
        from[r] = c;
        // the file's space has the other hand: a turn about an axis is the other way round
        sign[r] = -m[r][c].signum();
        m[r] = [0.0; 3];
        for row in &mut m {
            row[c] = 0.0;
        }
    }
    let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
    for r in 0..3 {
        let (x, y) = (sign[r] * lo[from[r]] as f64, sign[r] * hi[from[r]] as f64);
        a[r] = x.min(y) + 0.0;
        b[r] = x.max(y) + 0.0;
    }
    (a, b)
}

/// The number each bone goes by: its place once every bone also comes after the one whose turn or move it takes, where
/// both have the same transform order.
fn numbers(bones: &[pmx::Bone]) -> Vec<i32> {
    let n = bones.len();
    let order = settled(n, |i| {
        let b = &bones[i];
        let source = b.grant.as_ref().and_then(|g| other(n, i, g.parent)).filter(|s| bones[*s].layer == b.layer);
        [other(n, i, b.parent), source].into_iter().flatten()
    });
    let mut number = vec![0; n];
    for (k, i) in order.into_iter().enumerate() {
        number[i] = k as i32;
    }
    number
}

/// The bone's values as the file has them, by the names the scene keeps them under.
fn mmd_bone(b: &pmx::Bone, number: i32, first: &str, named: impl Fn(i32) -> (String, i32), tip: bool, angle: f32) -> Props {
    let mut m = plain_mmd_bone(false);
    let mut set = |k: &str, v: Val| {
        m.0.insert(k, v);
    };
    set("name_j", Val::from(first));
    set("name_e", Val::from(&*b.name_en));
    set("bone_id", Val::from(number));
    set("transform_order", Val::from(b.layer));
    set("is_controllable", Val::from(b.controllable));
    set("transform_after_dynamics", Val::from(b.after_physics));
    set("is_tip", Val::from(tip));
    set("ik_rotation_constraint", Val::from(angle));
    if let Some(a) = b.fixed_axis {
        set("enabled_fixed_axis", Val::from(true));
        set("fixed_axis", Val::from(a));
    }
    if let Some((x, z)) = b.local_axes {
        set("enabled_local_axes", Val::from(true));
        set("local_axis_x", Val::from(x));
        set("local_axis_z", Val::from(z));
    }
    if let Some(g) = &b.grant {
        set("has_additional_rotation", Val::from(g.rotate));
        set("has_additional_location", Val::from(g.shift));
        let (name, number) = named(g.parent);
        set("additional_transform_bone", Val::from(name));
        set("additional_transform_bone_id", Val::from(number));
        set("additional_transform_influence", Val::from(g.ratio));
    }
    match b.tail {
        Tail::Bone(t) => {
            set("display_connection_type", Val::from("BONE"));
            let (name, number) = named(t);
            set("display_connection_bone", Val::from(name));
            set("display_connection_bone_id", Val::from(number));
        }
        Tail::Offset(_) => set("display_connection_type", Val::from("OFFSET")),
    }
    m
}

/// A bone the file does not have.
pub fn plain_mmd_bone(dirty: bool) -> Props {
    static PLAIN: LazyLock<Bag> = LazyLock::new(|| {
        let v: [(&str, Val); 23] = [
            ("name", "".into()),
            ("name_j", "".into()),
            ("name_e", "".into()),
            ("bone_id", (-1).into()),
            ("transform_order", 0.into()),
            ("is_controllable", true.into()),
            ("transform_after_dynamics", false.into()),
            ("enabled_fixed_axis", false.into()),
            ("fixed_axis", [0.0f64; 3].into()),
            ("enabled_local_axes", false.into()),
            ("local_axis_x", [1.0f64, 0.0, 0.0].into()),
            ("local_axis_z", [0.0f64, 0.0, 1.0].into()),
            ("is_tip", false.into()),
            ("ik_rotation_constraint", 1.0.into()),
            ("has_additional_rotation", false.into()),
            ("has_additional_location", false.into()),
            ("additional_transform_bone", "".into()),
            ("additional_transform_bone_id", (-1).into()),
            ("additional_transform_influence", 1.0.into()),
            ("is_additional_transform_dirty", false.into()),
            ("display_connection_bone", "".into()),
            ("display_connection_bone_id", (-1).into()),
            ("display_connection_type", "OFFSET".into()),
        ];
        v.into_iter().collect()
    });
    let mut m = PLAIN.clone();
    if dirty {
        m.set("is_additional_transform_dirty", true);
    }
    Props(m)
}

pub fn collection(name: &str, visible: bool, bones: Vec<String>) -> BoneCollection {
    BoneCollection {
        name: name.into(),
        parent: None,
        is_visible: visible,
        is_solo: false,
        is_visible_effectively: visible,
        bones,
    }
}

/// The bone collections: the hidden ones, then one a display frame that shows a bone, frames of one name together.
fn collections(model: &Model, names: &[String], rest: &[RestBone], shadows: &[String], dummies: &[String]) -> Vec<BoneCollection> {
    // the hidden bones in the armature's order, a frame's as it lists them
    let shown = |mine: &[String]| rest.iter().map(|b| &b.name).filter(|n| mine.contains(n)).cloned().collect();
    let mut groups: Vec<(String, Vec<String>)> = vec![
        ("mmd_shadow".into(), shown(shadows)),
        ("mmd_dummy".into(), shown(dummies)),
    ];
    for f in &model.frames {
        for item in &f.items {
            let Item::Bone(b) = item else { continue };
            let Some(bone) = usize::try_from(*b).ok().and_then(|b| names.get(b)) else { continue };
            if f.name.is_empty() {
                continue;
            }
            let k = groups.iter().position(|g| g.0 == f.name).unwrap_or_else(|| {
                groups.push((f.name.clone(), Vec::new()));
                groups.len() - 1
            });
            if !groups[k].1.contains(bone) {
                groups[k].1.push(bone.clone());
            }
        }
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(i, (name, bones))| collection(&name, i > 1, bones))
        .collect()
}
