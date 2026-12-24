//! Parts of a PMX taken into model space (`model/pmx_take.py`; indices and choices exact, numbers within 1e-5).
//!
//! [`take`] cuts the named materials out of a PMX: one list of vertices (what two materials share, such as a neck's ring,
//! stays shared), faces a material, weights by bone name, the bones the kept skin needs, the morphs that still make sense,
//! and the rigid bodies and joints on the kept bones when asked. The model is scaled about the floor, and the head once more
//! about its bone, blended by weight so the neck runs over smoothly.
//!
//! PMX (x, y, z) becomes (x, z, y) times the unit; triangles turn counter-clockwise; v runs up.

use crate::assemble::matrix_xyz;
use crate::listed;
use crate::pmx_recolor::{Rule, recolor};
use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DMat3, DVec2, DVec3};
use image::RgbaImage;
use mk_geo::geo::{Faces, rot_x, rot_y, rot_z};
use mk_model::pmx::{self, MaterialOffset, Offsets};
use mk_model_core::part::{
    Bone, Grant, Ik, IkLink, Joint, Material, Mesh, Mode, Panel, RigidBody, Shape, SphereMode,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

/// A PMX place or direction in model space's axes.
pub fn to_model(p: [f32; 3]) -> DVec3 {
    let [x, y, z] = p.map(f64::from);
    DVec3::new(x, z, y)
}

/// The rotation of a PMX rigid body or joint in model space.
pub fn turn_of(rot: [f32; 3]) -> DMat3 {
    let [a, b, c] = rot.map(f64::from);
    rot_z(-b) * rot_x(-a) * rot_y(-c)
}

/// The same as a turn about x, then y, then z: the way back from [`crate::assemble::pmx_euler`].
pub fn model_euler(rot: [f32; 3]) -> DVec3 {
    let r = turn_of(rot);
    let at = |row: usize, col: usize| r.col(col)[row];
    let s = -at(2, 0);
    let y = s.clamp(-1.0, 1.0).asin();
    let e = if s.abs() < 1.0 - 1e-9 {
        DVec3::new(at(2, 1).atan2(at(2, 2)), y, at(1, 0).atan2(at(0, 0)))
    } else {
        DVec3::new((-at(1, 2)).atan2(at(1, 1)), y, 0.0)
    };
    debug_assert!(matrix_xyz(e).abs_diff_eq(r, 1e-6));
    e
}

/// The file at a PMX's own path `rel` beside it, whatever its slashes and capitals; None when there is none.
pub fn find_file(root: &Path, rel: &str) -> Option<PathBuf> {
    let rel = rel.replace('\\', "/");
    let straight = root.join(&rel);
    if straight.is_file() {
        return Some(straight);
    }
    let mut at = root.to_owned();
    for part in rel.split('/').filter(|p| !p.is_empty()) {
        let want = part.to_lowercase();
        let hit = |e: &std::fs::DirEntry| e.file_name().to_string_lossy().to_lowercase() == want;
        at = std::fs::read_dir(&at).ok()?.flatten().find(hit)?.path();
    }
    at.is_file().then_some(at)
}

/// The picture a PMX's texture number names, as a whole path.
pub(crate) fn texture_file(model: &pmx::Model, root: &Path, i: i32) -> Option<PathBuf> {
    let f = find_file(root, model.textures.get(usize::try_from(i).ok()?)?)?;
    Some(f.canonicalize().unwrap_or(f))
}

// ------------------------------------------------------------------------------------------------ what is asked and got
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    /// Metres a PMX unit.
    pub unit: f64,
    /// Everything, about the floor.
    pub scale: f64,
    /// A bone, and how much bigger still what hangs on it is made about its head.
    pub head: Option<(&'a str, f64)>,
    pub skip_morphs: &'a [String],
    /// Whether the rigid bodies and joints on the kept bones come along.
    pub bodies: bool,
    /// Bones kept with their ancestors, and bones dropped with all that hangs on them, whatever the rule says.
    pub keep_bones: &'a [String],
    pub drop_bones: &'a [String],
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options { unit: 0.08, scale: 1.0, head: None, skip_morphs: &[], bodies: false, keep_bones: &[], drop_bones: &[] }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Toon {
    None,
    File(PathBuf),
    /// One of MMD's own ten.
    Shared(u8),
}

/// A kept material.
#[derive(Clone, Debug, PartialEq)]
pub struct TakeMaterial {
    /// Everything but its pictures.
    pub look: Material,
    pub texture: Option<PathBuf>,
    pub sphere: Option<PathBuf>,
    pub toon: Toon,
}

/// What a kept morph does.
#[derive(Clone, Debug, PartialEq)]
pub enum Change {
    /// Vertices of the take (rising) and how far each moves (m).
    Vertex { ids: Vec<u32>, by: Vec<DVec3> },
    /// The material's name (None: all of them) and the change.
    Material(Vec<(Option<String>, MaterialOffset)>),
    /// Other kept morphs and their shares.
    Group(Vec<(String, f64)>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct TakeMorph {
    pub name: String,
    pub name_en: String,
    pub panel: Panel,
    pub change: Change,
}

#[derive(Clone, Debug)]
pub struct Take {
    pub verts: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    /// v up.
    pub uv: Vec<DVec2>,
    pub edge: Vec<f64>,
    /// Each vertex's number in the PMX.
    pub src_ids: Vec<u32>,
    /// Each kept material's triangles, in the order asked for.
    pub faces: Vec<(String, Vec<[u32; 3]>)>,
    pub weights: Vec<(String, Vec<f64>)>,
    pub materials: Vec<TakeMaterial>,
    /// Parents first.
    pub bones: Vec<Bone>,
    pub morphs: Vec<TakeMorph>,
    pub bodies: Vec<RigidBody>,
    pub joints: Vec<Joint>,
    pub frames: Vec<(String, Vec<String>)>,
    /// How much of each vertex hangs on the head's bones.
    pub head_weight: Vec<f64>,
    /// Where the head was enlarged about.
    pub pivot: Option<DVec3>,
    pub dropped_bones: Vec<String>,
    pub dropped_materials: Vec<String>,
    /// Kept vertices that bend by a sphere in MMD, and are taken as plainly weighted ones.
    pub sdef_vertices: usize,
    /// The PMX's folder.
    pub root: PathBuf,
}

/// Some of a take's materials as a mesh of their own.
#[derive(Clone, Debug)]
pub struct Piece {
    pub mesh: Mesh,
    /// Each vertex's number in the take.
    pub ids: Vec<u32>,
    pub vert_uv: Vec<DVec2>,
}

impl Take {
    pub fn bone(&self, name: &str) -> Result<&Bone> {
        self.bones.iter().find(|b| b.name == name).ok_or_else(|| anyhow!("bone '{name}' was not taken"))
    }

    pub fn has_bone(&self, name: &str) -> bool {
        self.bones.iter().any(|b| b.name == name)
    }

    pub fn material(&self, name: &str) -> Option<&TakeMaterial> {
        self.materials.iter().find(|m| m.look.name == name)
    }

    /// The materials `names` with the vertices they use, their weights and vertex morphs.
    pub fn piece<S: AsRef<str>>(&self, names: &[S]) -> Result<Piece> {
        let mut tris = Vec::with_capacity(names.len());
        for n in names.iter().map(AsRef::as_ref) {
            let found = self.faces.iter().find(|f| f.0 == n);
            let have = || format!("material '{n}' was not taken (have {})", listed(self.faces.iter().map(|f| &f.0)));
            tris.push(&found.with_context(have)?.1);
        }
        let mut local = vec![u32::MAX; self.verts.len()];
        tris.iter().flat_map(|t| t.iter().flatten()).for_each(|&v| local[v as usize] = 0);
        let ids: Vec<u32> = (0..local.len() as u32).filter(|&v| local[v as usize] == 0).collect();
        ids.iter().zip(0..).for_each(|(&v, i)| local[v as usize] = i);
        let faces: Faces = tris.iter().flat_map(|t| t.iter().map(|t| t.map(|v| local[v as usize]))).collect();
        let vert_uv: Vec<DVec2> = ids.iter().map(|&v| self.uv[v as usize]).collect();
        let mut morphs = Vec::new();
        for m in &self.morphs {
            let Change::Vertex { ids: moved, by } = &m.change else { continue };
            let mut d = vec![DVec3::ZERO; ids.len()];
            let mut any = false;
            for (&v, by) in moved.iter().zip(by).filter(|(v, _)| local[**v as usize] != u32::MAX) {
                d[local[v as usize] as usize] += *by;
                any = true;
            }
            if any {
                morphs.push((m.name.clone(), d));
            }
        }
        let of = |w: &[f64]| ids.iter().map(|&v| w[v as usize]).collect::<Vec<f64>>();
        let weights = self.weights.iter().map(|(b, w)| (b.clone(), of(w))).filter(|(_, w)| w.iter().any(|w| *w > 0.0));
        let mesh = Mesh {
            verts: ids.iter().map(|&v| self.verts[v as usize]).collect(),
            uv: Some(faces.flat.iter().map(|&v| vert_uv[v as usize]).collect()),
            face_mat: Some(tris.iter().zip(0..).flat_map(|(t, i)| std::iter::repeat_n(i, t.len())).collect()),
            mats: names.iter().map(|n| n.as_ref().to_owned()).collect(),
            weights: weights.collect(),
            normals: Some(ids.iter().map(|&v| self.normals[v as usize]).collect()),
            faces,
            morphs,
            ..Default::default()
        };
        Ok(Piece { mesh, ids, vert_uv })
    }
}

// ------------------------------------------------------------------------------------------------ taking
/// The bones' tree, by number.
struct Tree {
    parents: Vec<Option<usize>>,
    children: Vec<Vec<usize>>,
    /// Parents first, else as they are.
    order: Vec<usize>,
}

impl Tree {
    fn new(m: &pmx::Model) -> Tree {
        fn emit(i: usize, parents: &[Option<usize>], seen: &mut [bool], out: &mut Vec<usize>) {
            if std::mem::replace(&mut seen[i], true) {
                return;
            }
            if let Some(p) = parents[i] {
                emit(p, parents, seen, out);
            }
            out.push(i);
        }
        let n = m.bones.len();
        let parents: Vec<_> = m.bones.iter().map(|b| usize::try_from(b.parent).ok()).collect();
        let mut children = vec![Vec::new(); n];
        for (i, p) in parents.iter().enumerate() {
            if let Some(p) = p {
                children[*p].push(i);
            }
        }
        let (mut seen, mut order) = (vec![false; n], Vec::with_capacity(n));
        (0..n).for_each(|i| emit(i, &parents, &mut seen, &mut order));
        Tree { parents, children, order }
    }

    fn mark_subtree(&self, i: usize, into: &mut [bool]) {
        let mut stack = vec![i];
        while let Some(i) = stack.pop() {
            into[i] = true;
            stack.extend(&self.children[i]);
        }
    }

    fn mark_ancestors(&self, i: usize, into: &mut [bool]) {
        let mut at = Some(i);
        while let Some(i) = at.filter(|&i| !into[i]) {
            into[i] = true;
            at = self.parents[i];
        }
    }

    /// Each bone, and whether something at it or below it is marked.
    fn holds(&self, marked: &[bool]) -> Vec<bool> {
        let mut out = marked.to_vec();
        for &i in self.order.iter().rev() {
            if let Some(p) = self.parents[i] {
                out[p] |= out[i];
            }
        }
        out
    }
}

/// The bones a take keeps: those kept skin hangs on and their ancestors; every bone no skin hangs on (controls, IK, twists,
/// tips) unless what is below it serves dropped skin alone; and the bones IK and grants of the kept ones name.
fn kept_bones(m: &pmx::Model, tree: &Tree, used: &[bool], dropped: &[bool], keep: &[usize], drop: &[usize]) -> Vec<bool> {
    let n = m.bones.len();
    let mut required = vec![false; n];
    (0..n).filter(|&b| used[b]).chain(keep.iter().copied()).for_each(|b| tree.mark_ancestors(b, &mut required));
    let mut forced = vec![false; n];
    drop.iter().for_each(|&b| tree.mark_subtree(b, &mut forced));
    let serves = tree.holds(dropped);
    let mut kept = required.clone();
    loop {
        let mut changed = false;
        for &i in &tree.order {
            if !kept[i] && !forced[i] && !serves[i] && tree.parents[i].is_none_or(|p| kept[p]) {
                kept[i] = true;
                changed = true;
            }
        }
        for i in (0..n).filter(|&i| kept[i]).collect::<Vec<_>>() {
            let b = &m.bones[i];
            let grant = b.grant.iter().filter(|g| g.rotate || g.shift).map(|g| g.parent);
            let ik = b.ik.iter().flat_map(|ik| std::iter::once(ik.target).chain(ik.links.iter().map(|l| l.bone)));
            for j in grant.chain(ik).filter_map(|j| usize::try_from(j).ok()) {
                if !kept[j] {
                    tree.mark_ancestors(j, &mut kept);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    (0..n).for_each(|i| kept[i] &= !forced[i] || required[i]);
    kept
}

/// The bones a vertex hangs on and their weights.
fn weights_of(v: &pmx::Vertices, i: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
    let n = v.kind[i].bones();
    let mut w = v.weights[i].map(f64::from);
    if n == 2 {
        w[1] = 1.0 - w[0]; // the file has the first alone; the second in 32 bits is rounded
    }
    v.bones[i].into_iter().zip(w).take(n).filter(|(b, w)| *b >= 0 && *w > 0.0).map(|(b, w)| (b as usize, w))
}

fn panel(p: u8) -> Panel {
    match p {
        1 => Panel::Brow,
        2 => Panel::Eye,
        3 => Panel::Mouth,
        _ => Panel::Other,
    }
}

/// Cuts `materials` out of the PMX (or PMD) at `path`.
pub fn take<S: AsRef<str>>(path: &Path, materials: &[S], o: &Options) -> Result<Take> {
    let model = mk_model::read(path)?;
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    take_from(&model, path.parent().unwrap_or(Path::new("")), &file, materials, o)
}

/// Cuts `materials` out of a model read already; `root` is its folder, `file` its name in messages.
pub fn take_from<S: AsRef<str>>(model: &pmx::Model, root: &Path, file: &str, materials: &[S], o: &Options) -> Result<Take> {
    let mat_at = |n: &str| model.materials.iter().position(|m| m.name == n);
    let wanted: Vec<&str> = materials.iter().map(AsRef::as_ref).collect();
    let missing: Vec<&&str> = wanted.iter().filter(|w| mat_at(w).is_none()).collect();
    if !missing.is_empty() {
        let has = listed(model.materials.iter().map(|m| &m.name));
        bail!("take: materials {} are not in {file} (it has {has})", listed(missing));
    }
    let mut starts = Vec::with_capacity(model.materials.len());
    model.materials.iter().fold(0, |at, m| {
        starts.push(at);
        at + m.index_count / 3
    });
    let all = model.faces.as_chunks::<3>().0;
    let tris = |mi: usize| {
        let t = all[starts[mi]..][..model.materials[mi].index_count / 3].iter().map(|&[a, b, c]| [c, b, a]);
        t.filter(|[a, b, c]| a != b && b != c && a != c)
    };
    let kept_mats: Vec<usize> = wanted.iter().filter_map(|w| mat_at(w)).collect();

    let v = &model.vertices;
    let nv = v.len();
    let (mut mine, mut others) = (vec![false; nv], vec![false; nv]);
    for mi in 0..model.materials.len() {
        let into = if kept_mats.contains(&mi) { &mut mine } else { &mut others };
        tris(mi).flatten().for_each(|v| into[v as usize] = true);
    }
    let ids: Vec<u32> = (0..nv as u32).filter(|&i| mine[i as usize]).collect();
    let mut local = vec![u32::MAX; nv];
    ids.iter().zip(0..).for_each(|(&v, i)| local[v as usize] = i);
    let faces = wanted.iter().zip(&kept_mats);
    let faces = faces.map(|(w, &mi)| (w.to_string(), tris(mi).map(|t| t.map(|v| local[v as usize])).collect())).collect();

    let names: Vec<&str> = model.bones.iter().map(|b| b.name.as_str()).collect();
    let bone_at: HashMap<&str, usize> = names.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    ensure!(bone_at.len() == names.len(), "take: {file} has duplicate bone names");
    let find = |what: &str, n: &str| {
        bone_at.get(n).copied().ok_or_else(|| anyhow!("take: {what} '{n}' is not a bone of {file}"))
    };
    let tree = Tree::new(model);
    let hung = |on: &dyn Fn(usize) -> bool| {
        let mut out = vec![false; names.len()];
        (0..nv).filter(|&i| on(i)).flat_map(|i| weights_of(v, i)).for_each(|(b, _)| out[b] = true);
        out
    };
    let (used, dropped) = (hung(&|i| mine[i]), hung(&|i| others[i] && !mine[i]));
    let drop: Vec<usize> = o.drop_bones.iter().map(|n| find("drop_bones", n)).collect::<Result<_>>()?;
    let keep: Vec<usize> = o.keep_bones.iter().map(|n| find("keep_bones", n)).collect::<Result<_>>()?;
    let kept = kept_bones(model, &tree, &used, &dropped, &keep, &drop);

    // ---- the scale about the floor, then the head's about its bone
    let place = o.unit * o.scale;
    // one factor after the other, as the Python: mirrored places stay mirrored to the last bit
    let placed = |p: [f32; 3]| to_model(p) * o.unit * o.scale;
    let mut on_head = vec![false; names.len()];
    let head = match o.head {
        None => None,
        Some((n, factor)) => {
            let b = find("head bone", n)?;
            tree.mark_subtree(b, &mut on_head);
            Some((placed(model.bones[b].pos), factor))
        }
    };
    let mut slot: Vec<Option<usize>> = vec![None; names.len()];
    let mut weights: Vec<(String, Vec<f64>)> = Vec::new();
    let mut head_weight = vec![0.0; ids.len()];
    for (k, &i) in ids.iter().enumerate() {
        // the sums run over the bones in the order the table got them, a bone named twice once
        let mut mine: Vec<(usize, usize)> = Vec::with_capacity(4);
        for (b, w) in weights_of(v, i as usize) {
            let at = *slot[b].get_or_insert_with(|| {
                weights.push((names[b].to_owned(), vec![0.0; ids.len()]));
                weights.len() - 1
            });
            weights[at].1[k] += w;
            if !mine.contains(&(at, b)) {
                mine.push((at, b));
            }
        }
        mine.sort_unstable();
        let sum: f64 = mine.iter().map(|m| weights[m.0].1[k]).sum();
        mine.iter().for_each(|m| weights[m.0].1[k] /= sum);
        mine.sort_unstable_by_key(|m| m.1);
        head_weight[k] = mine.iter().filter(|m| on_head[m.1]).map(|m| weights[m.0].1[k]).sum();
    }
    let factor = head.map_or(1.0, |h| h.1);
    let grown: Vec<f64> = head_weight.iter().map(|w| 1.0 + w * (factor - 1.0)).collect();
    let about = |p: DVec3, k: f64| head.map_or(p, |(pivot, _)| pivot + (p - pivot) * k);
    let bone_place = |p: [f32; 3], owner: usize| if on_head[owner] { about(placed(p), factor) } else { placed(p) };

    // ---- bones
    let convert = |i: usize| -> Result<Bone> {
        let b = &model.bones[i];
        let name = |i: i32| names[i as usize].to_owned();
        let head = bone_place(b.pos, i);
        let (mut tail, mut tail_bone) = (None, String::new());
        match b.tail {
            pmx::Tail::Offset(t) => {
                let t = placed(t) * if on_head[i] { factor } else { 1.0 };
                tail = (t.length() > 1e-9).then_some(head + t);
            }
            pmx::Tail::Bone(t) if t >= 0 && kept[t as usize] => tail_bone = name(t),
            pmx::Tail::Bone(t) if t >= 0 => tail = Some(bone_place(model.bones[t as usize].pos, t as usize)),
            pmx::Tail::Bone(_) => {}
        }
        let degrees = |v: [f32; 3]| v.map(|x| f64::from(x).to_degrees());
        Ok(Bone {
            name: b.name.clone(),
            head,
            tail,
            parent: if b.parent >= 0 { name(b.parent) } else { String::new() },
            name_en: b.name_en.clone(),
            tail_bone,
            visible: b.visible,
            movable: b.movable,
            rotatable: b.rotatable,
            deform: used[i],
            layer: b.layer,
            after_physics: b.after_physics,
            fixed_axis: b.fixed_axis.map(to_model),
            local: b.local_axes.map(|(x, z)| [to_model(x), to_model(z)]),
            grant: b.grant.filter(|g| (g.rotate || g.shift) && g.parent >= 0).map(|g| Grant {
                parent: name(g.parent),
                rotate: g.rotate,
                translate: g.shift,
                ratio: g.ratio.into(),
            }),
            ik: b.ik.as_ref().map(|ik| Ik {
                target: name(ik.target),
                iterations: ik.loops as u32,
                angle: f64::from(ik.angle).to_degrees(),
                chain: (ik.links.iter())
                    .map(|l| IkLink { bone: name(l.bone), limit: l.limit.map(|(lo, hi)| [degrees(lo), degrees(hi)]) })
                    .collect(),
            }),
            semantic: String::new(),
        })
    };
    let bones = tree.order.iter().filter(|&&i| kept[i]).map(|&i| convert(i)).collect::<Result<_>>()?;

    let (bodies, joints) = if o.bodies {
        let grow = |b: usize| if on_head[b] { factor } else { 1.0 };
        physics(model, &kept, &names, place, &|p, b| about(placed(p), grow(b)), &grow)
    } else {
        Default::default()
    };
    let frames = model.frames.iter().filter(|f| !f.special).filter_map(|f| {
        let member = |i: &pmx::Item| match i {
            pmx::Item::Bone(b) if kept[*b as usize] => Some(names[*b as usize].to_owned()),
            _ => None,
        };
        let members: Vec<String> = f.items.iter().filter_map(member).collect();
        (!members.is_empty()).then(|| (f.name.clone(), members))
    });
    Ok(Take {
        verts: ids.iter().zip(&grown).map(|(&i, &k)| about(placed(v.pos[i as usize]), k)).collect(),
        normals: (ids.iter().map(|&i| to_model(v.normal[i as usize])).map(|n| n / n.length().max(1e-12))).collect(),
        uv: ids.iter().map(|&i| v.uv[i as usize].map(f64::from)).map(|[u, v]| DVec2::new(u, 1.0 - v)).collect(),
        edge: ids.iter().map(|&i| v.edge_scale[i as usize].into()).collect(),
        faces,
        weights,
        materials: kept_mats.iter().map(|&i| material(model, root, i)).collect(),
        bones,
        morphs: morphs(model, &local, &kept_mats, o.skip_morphs, |v, d| placed(d) * grown[v as usize]),
        bodies,
        joints,
        frames: frames.collect(),
        head_weight,
        pivot: head.map(|h| h.0),
        dropped_bones: (0..names.len()).filter(|&i| !kept[i]).map(|i| names[i].to_owned()).collect(),
        dropped_materials: model.materials.iter().map(|m| &m.name).filter(|n| !wanted.contains(&n.as_str())).cloned().collect(),
        sdef_vertices: ids.iter().filter(|&&i| v.kind[i as usize] == pmx::Kind::Sdef).count(),
        src_ids: ids,
        root: root.to_owned(),
    })
}

fn material(model: &pmx::Model, root: &Path, i: usize) -> TakeMaterial {
    let m = &model.materials[i];
    let f3 = |v: [f32; 3]| v.map(f64::from);
    let f4 = |v: [f32; 4]| v.map(f64::from);
    let look = Material {
        name: m.name.clone(),
        name_en: m.name_en.clone(),
        diffuse: f4(m.diffuse),
        specular: f3(m.specular),
        shininess: m.shininess.into(),
        ambient: f3(m.ambient),
        double_sided: m.double_sided,
        edge: m.edge,
        edge_color: f4(m.edge_color),
        edge_size: m.edge_size.into(),
        drop_shadow: m.ground_shadow,
        self_shadow_map: m.self_shadow_map,
        self_shadow: m.self_shadow,
        comment: m.memo.clone(),
        sphere_mode: match m.sphere_mode {
            1 => SphereMode::Mul,
            2 => SphereMode::Add,
            _ => SphereMode::None,
        },
        ..Default::default()
    };
    let toon = if m.toon_shared {
        Toon::Shared(m.toon as u8)
    } else {
        texture_file(model, root, m.toon).map_or(Toon::None, Toon::File)
    };
    let sphere = (1..=3).contains(&m.sphere_mode).then(|| texture_file(model, root, m.sphere_texture)).flatten();
    TakeMaterial { look, texture: texture_file(model, root, m.texture), sphere, toon }
}

/// The morphs with something left to change, in the PMX's order: vertices and materials that were kept, and groups of such.
fn morphs(m: &pmx::Model, local: &[u32], mats: &[usize], skip: &[String], moved: impl Fn(u32, [f32; 3]) -> DVec3) -> Vec<TakeMorph> {
    let kept = |i: usize| -> Option<Change> {
        match &m.morphs[i].offsets {
            Offsets::Vertex(o) => {
                let mut o: Vec<(u32, DVec3)> = (o.iter())
                    .filter_map(|&(v, d)| Some(local[v as usize]).filter(|v| *v != u32::MAX).map(|v| (v, moved(v, d))))
                    .collect();
                o.sort_by_key(|o| o.0);
                let (ids, by): (Vec<u32>, Vec<DVec3>) = o.into_iter().unzip();
                (!ids.is_empty()).then_some(Change::Vertex { ids, by })
            }
            Offsets::Material(o) => {
                let of = |o: &MaterialOffset| match usize::try_from(o.index) {
                    Err(_) => Some((None, *o)),
                    Ok(i) => mats.contains(&i).then(|| (Some(m.materials[i].name.clone()), *o)),
                };
                let o: Vec<_> = o.iter().filter_map(of).collect();
                (!o.is_empty()).then_some(Change::Material(o))
            }
            _ => None,
        }
    };
    let skip: HashSet<&str> = skip.iter().map(String::as_str).collect();
    let mut out: BTreeMap<usize, Change> =
        (0..m.morphs.len()).filter(|&i| !skip.contains(m.morphs[i].name.as_str())).filter_map(|i| Some((i, kept(i)?))).collect();
    let alive: HashSet<&str> = out.keys().map(|&i| m.morphs[i].name.as_str()).collect();
    let mut groups = Vec::new();
    for (i, g) in m.morphs.iter().enumerate().filter(|(_, g)| !skip.contains(g.name.as_str())) {
        let Offsets::Group(o) = &g.offsets else { continue };
        let of = |&(i, r): &(i32, f32)| Some(&m.morphs[i as usize].name).filter(|n| alive.contains(n.as_str())).map(|n| (n.clone(), f64::from(r)));
        let members: Vec<_> = o.iter().filter_map(of).collect();
        if !members.is_empty() {
            groups.push((i, Change::Group(members)));
        }
    }
    out.extend(groups);
    let of = |(i, change)| {
        let s: &pmx::Morph = &m.morphs[i];
        TakeMorph { name: s.name.clone(), name_en: s.name_en.clone(), panel: panel(s.panel), change }
    };
    out.into_iter().map(of).collect()
}

/// The rigid bodies on kept bones (their places by `at`, their sizes times `grow` of their bone) and the joints between them.
fn physics(
    m: &pmx::Model, kept: &[bool], names: &[&str], place: f64, at: &dyn Fn([f32; 3], usize) -> DVec3, grow: &dyn Fn(usize) -> f64,
) -> (Vec<RigidBody>, Vec<Joint>) {
    let mut taken = HashSet::new();
    let mut bodies = Vec::new();
    for (i, b) in m.bodies.iter().enumerate() {
        let Some(bone) = usize::try_from(b.bone).ok().filter(|&b| kept[b]) else { continue };
        let k = place * grow(bone);
        let [x, y, _] = b.size.map(|s| f64::from(s) * k);
        taken.insert(i as i32);
        bodies.push(RigidBody {
            name: b.name.clone(),
            bone: names[bone].to_owned(),
            shape: match b.shape {
                0 => Shape::Sphere { radius: x },
                1 => Shape::Box { half: to_model(b.size) * k },
                _ => Shape::Capsule { radius: x, height: y },
            },
            location: at(b.pos, bone),
            rotation: model_euler(b.rot),
            mode: match b.mode {
                1 => Mode::Dynamic,
                2 => Mode::DynamicBone,
                _ => Mode::Static,
            },
            group: b.group,
            no_collide: !b.mask,
            mass: b.mass.into(),
            damping: [b.linear_damping.into(), b.angular_damping.into()],
            friction: b.friction.into(),
            bounce: b.restitution.into(),
        });
    }
    let joints = m.joints.iter().filter(|j| taken.contains(&j.body_a) && taken.contains(&j.body_b)).map(|j| Joint {
        name: j.name.clone(),
        a: m.bodies[j.body_a as usize].name.clone(),
        b: m.bodies[j.body_b as usize].name.clone(),
        location: to_model(j.pos) * place,
        rotation: model_euler(j.rot),
        move_lo: to_model(j.move_lo) * place,
        move_hi: to_model(j.move_hi) * place,
        rot_lo: -to_model(j.rot_hi),
        rot_hi: -to_model(j.rot_lo),
        spring_move: to_model(j.spring_move),
        spring_rot: to_model(j.spring_rot),
    });
    (bodies, joints.collect())
}

// ------------------------------------------------------------------------------------------------ materials
/// A place's own edit of a picture (a painter's, say).
pub type Hook<'a> = (PathBuf, &'a dyn Fn(RgbaImage) -> RgbaImage);

/// The pictures a character took from PMX files so far, so one picture is written once however often it is named.
#[derive(Clone, Debug, Default)]
pub struct Taken {
    /// By content: the file it was written to, and whether it is see-through somewhere.
    files: HashMap<blake3::Hash, (String, bool)>,
    stems: HashSet<String>,
}

fn content(path: &Path) -> Result<blake3::Hash> {
    Ok(blake3::hash(&std::fs::read(path).with_context(|| path.display().to_string())?))
}

pub fn safe_stem(path: &Path) -> String {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let words: Vec<&str> = stem.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect();
    if words.is_empty() { "tex".into() } else { words.join("_").to_lowercase() }
}

/// The materials `names` of a take (None: all) as a part's own: their pictures edited by the `rules` in order and then by a
/// hook, and handed to `save` (stem, picture), which gives the file name back. Rules and hooks find their picture by what is
/// in the file: a PMX often lists one twice.
pub fn part_materials(
    tk: &Take, names: Option<&[&str]>, rules: &[Rule], hooks: &[Hook], prefix: &str, taken: &mut Taken,
    save: &mut dyn FnMut(&str, &RgbaImage) -> Result<String>,
) -> Result<Vec<Material>> {
    let within = |p: &Path| if p.is_absolute() { Some(p.to_owned()).filter(|p| p.is_file()) } else { find_file(&tk.root, &p.to_string_lossy()) };
    let mut by: HashMap<blake3::Hash, Vec<Rule>> = HashMap::new();
    for r in rules {
        let f = within(Path::new(&r.texture));
        let f = f.with_context(|| format!("recolor rule texture '{}' is not in {}", r.texture, tk.root.display()))?;
        by.entry(content(&f)?).or_default().push(r.clone());
    }
    let mut hooked = HashMap::new();
    for (p, f) in hooks {
        if let Some(p) = within(p) {
            hooked.insert(content(&p)?, *f);
        }
    }
    let mut edited: HashMap<blake3::Hash, (String, bool)> = HashMap::new();
    let mut put = |path: Option<&Path>| -> Result<(String, bool)> {
        let Some(path) = path else { return Ok(Default::default()) };
        let source = content(path)?;
        if let Some(done) = edited.get(&source) {
            return Ok(done.clone());
        }
        let mut im = crate::picture::open(path)?.into_rgba8();
        if let Some(rules) = by.get(&source) {
            im = recolor(&im, rules);
        }
        if let Some(hook) = hooked.get(&source) {
            im = hook(im);
        }
        let mut made = blake3::Hasher::new();
        made.update(&im.width().to_le_bytes()).update(&im.height().to_le_bytes()).update(&im);
        let made = made.finalize();
        let done = match taken.files.get(&made) {
            Some(done) => done.clone(),
            None => {
                let first = format!("{prefix}{}", safe_stem(path));
                let stem = std::iter::once(first.clone()).chain((2..).map(|k| format!("{first}_{k}"))).find(|s| !taken.stems.contains(s));
                let stem = stem.unwrap_or(first);
                let done = (save(&stem, &im)?, im.pixels().any(|p| p.0[3] < 255));
                taken.stems.insert(stem);
                taken.files.insert(made, done.clone());
                done
            }
        };
        edited.insert(source, done.clone());
        Ok(done)
    };
    let all: Vec<&str>;
    let names = match names {
        Some(n) => n,
        None => {
            all = tk.materials.iter().map(|m| m.look.name.as_str()).collect();
            &all
        }
    };
    let mut out = Vec::with_capacity(names.len());
    for n in names {
        let m = tk.material(n).with_context(|| format!("material '{n}' was not taken"))?;
        let (texture, see) = put(m.texture.as_deref())?;
        let (sphere, _) = put(m.sphere.as_deref())?;
        let (toon, _) = put(if let Toon::File(f) = &m.toon { Some(f) } else { None })?;
        out.push(Material {
            alpha_blend: (see || m.look.diffuse[3] < 1.0) && !texture.is_empty(),
            sphere_mode: if sphere.is_empty() { SphereMode::None } else { m.look.sphere_mode },
            texture,
            sphere,
            toon,
            ..m.look.clone()
        });
    }
    Ok(out)
}
