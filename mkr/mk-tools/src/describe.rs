//! A model's description, `rig.json` (docs/design.md: Model description), from the PMX or PMD itself: its bones by their semantic
//! names, fingers, collision bodies, physics chains and their families, expressions, measurements and quirks.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use glam::{DMat3, DVec3};
use mk_base::bonemap;
use mk_base::families;
use mk_model::part::{Importer, Member, Model};
use mk_model::pmx::{self, Offsets};
use mkr_rig::scene::{Bone, Val};
use serde_json::{Map, Value, json};

use crate::common::{KEPT, make_room, round, sha1};

pub const SCHEMA: u32 = 2;
/// The size models are made at: metres a unit of the file.
pub const SCALE: f64 = 0.08;
/// The vertices of the shapes the importer draws a collision body with, counted in `stats.vertices`: sphere, box, capsule.
/// A sphere without a radius keeps the seams a real one is welded along.
const DRAWN: [usize; 3] = [34, 8, 34];
const POINT: usize = 54;

const PAIRS: [(&str, &str, &str); 4] =
    [("upper_arm", "arm", "elbow"), ("forearm", "elbow", "wrist"), ("thigh", "leg", "knee"), ("shin", "knee", "ankle")];

/// Six places, as Python's `round`.
fn six(v: DVec3) -> [f64; 3] {
    v.to_array().map(|x| round(x, 6))
}

/// The names a description repeats, a few of them.
fn some<S: AsRef<str>>(names: &[S], n: usize) -> String {
    names.iter().take(n).map(AsRef::as_ref).collect::<Vec<_>>().join(", ")
}

/// The armature's bones, by name.
struct Bones<'a> {
    all: &'a [Bone],
    at: HashMap<&'a str, usize>,
    parent: Vec<Option<usize>>,
    /// The children by name.
    children: Vec<Vec<usize>>,
    /// The names the file gives them; "" for a bone the importer added.
    jp: Vec<&'a str>,
    /// Of the size the armature is made at.
    size: f64,
}

impl<'a> Bones<'a> {
    fn new(model: &'a Model, size: f64) -> Bones<'a> {
        let all = &*model.rig.bones;
        let at: HashMap<&str, usize> = all.iter().enumerate().map(|(i, b)| (&*b.name, i)).collect();
        let parent: Vec<Option<usize>> = all.iter().map(|b| b.parent.as_deref().and_then(|p| at.get(p).copied())).collect();
        let mut children = vec![Vec::new(); all.len()];
        for (i, p) in parent.iter().enumerate() {
            if let Some(p) = *p {
                children[p].push(i);
            }
        }
        children.iter_mut().for_each(|c: &mut Vec<usize>| c.sort_unstable_by(|a, b| all[*a].name.cmp(&all[*b].name)));
        let jp = model.rig.pose.iter().map(|p| match p.mmd.0.get("name_j") {
            Some(Val::Str(s)) => &**s,
            _ => "",
        });
        Bones { all, at, parent, children, jp: jp.collect(), size }
    }

    fn name(&self, i: usize) -> &'a str {
        &self.all[i].name
    }

    fn head(&self, i: usize) -> DVec3 {
        DVec3::from_array(self.all[i].head_local) * self.size
    }

    fn tail(&self, i: usize) -> DVec3 {
        DVec3::from_array(self.all[i].tail_local) * self.size
    }

    /// The bone's rest matrix (armature space), by rows.
    fn rest32(&self, i: usize) -> Rows {
        let m = &self.all[i].matrix_local;
        std::array::from_fn(|r| std::array::from_fn(|c| (if c == 3 { m[4 * r + 3] * self.size } else { m[4 * r + c] }) as f32))
    }

    /// Bones the importer adds for granted turns and moves; not part of the PMX.
    fn helper(&self, i: usize) -> bool {
        self.name(i).starts_with("_dummy_") || self.name(i).starts_with("_shadow_")
    }
}

/// A rigid body, its bone's index in the armature, and its radius.
struct Body {
    bone: Option<usize>,
    moved: bool,
    radius: f64,
    said: Value,
}

/// The longest name an object keeps, in bytes.
const NAMED: usize = 63;

/// A matrix by its rows, in the importer's 32 bits.
type Rows = [[f32; 4]; 3];

/// The quaternion (w, x, y, z) of a turn given by its columns, from the greatest of its four numbers.
fn quat32([a, b, c]: [[f32; 3]; 3]) -> [f32; 4] {
    let (x, y, z) = (a[0], b[1], c[2]);
    let root = |t: f32, s: f32| if s < 0.0 { -2.0 * t.sqrt() } else { 2.0 * t.sqrt() };
    let (s, t) = ([b[2] - c[1], c[0] - a[2], a[1] - b[0]], [a[1] + b[0], a[2] + c[0], b[2] + c[1]]);
    if z >= 0.0 && x >= -y {
        let r = root(1.0 + x + y + z, 1.0);
        let k = 1.0 / r;
        [0.25 * r, s[0] * k, s[1] * k, s[2] * k]
    } else if z >= 0.0 {
        let r = root(1.0 - x - y + z, s[2]);
        let k = 1.0 / r;
        [s[2] * k, t[1] * k, t[2] * k, 0.25 * r]
    } else if x > y {
        let r = root(1.0 + x - y - z, s[0]);
        let k = 1.0 / r;
        [s[0] * k, 0.25 * r, t[0] * k, t[1] * k]
    } else {
        let r = root(1.0 - x + y - z, s[1]);
        let k = 1.0 / r;
        [s[1] * k, t[0] * k, 0.25 * r, t[2] * k]
    }
}

/// The rows of the turn `q` with the place `at`.
fn placed32(q: [f32; 4], at: [f32; 3]) -> Rows {
    let [w, x, y, z] = q.map(|v| std::f64::consts::SQRT_2 * v as f64);
    [
        [(1.0 - y * y - z * z) as f32, (x * y - w * z) as f32, (w * y + x * z) as f32, at[0]],
        [(w * z + x * y) as f32, (1.0 - x * x - z * z) as f32, (y * z - w * x) as f32, at[1]],
        [(x * z - w * y) as f32, (w * x + y * z) as f32, (1.0 - x * x - y * y) as f32, at[2]],
    ]
}

/// The inverse of a rest matrix by its cofactors, each a determinant of its own.
fn undone32(m: &Rows) -> Rows {
    let two = |a: f32, b: f32, c: f32, d: f32| a * d - b * c;
    let mut out = [[0.0; 4]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        let [g, h] = [[1, 2], [0, 2], [0, 1]][i];
        for (j, v) in row.iter_mut().take(3).enumerate() {
            let [a, b] = [[1, 2], [0, 2], [0, 1]][j];
            let c = two(m[a][g], m[a][h], m[b][g], m[b][h]);
            *v = if (i + j) % 2 == 0 { c } else { -c };
        }
        let [p, q, r] = m.map(|r| (r[g], r[h], r[3]));
        let c = p.0 * two(q.1, q.2, r.1, r.2) - q.0 * two(p.1, p.2, r.1, r.2) + r.0 * two(p.1, p.2, q.1, q.2);
        row[3] = if i == 1 { c } else { -c };
    }
    let det = m[0][0] * out[0][0] + m[1][0] * out[0][1] + m[2][0] * out[0][2];
    out.map(|r| r.map(|v| v / det))
}

/// `a` after `b`.
fn after32(a: &Rows, b: &Rows) -> Rows {
    a.map(|r| {
        std::array::from_fn(|j| {
            let last = if j == 3 { r[3] } else { 0.0 };
            (r[0] * b[0][j] + r[1] * b[1][j]) + (r[2] * b[2][j] + last)
        })
    })
}

/// Body `i`: place and turn in armature space, its shape in its bone's rest frame (sphere c R, capsule a b R, box M
/// half). All in the importer's own 32-bit steps: the sixth decimal shows them.
fn body(i: usize, b: &pmx::Body, model: &Model, bones: &Bones, scale: f64) -> Body {
    let by = scale as f32;
    let mut size = b.size.map(|x| (x * by).max(0.0));
    let at = [b.pos[0] * by, b.pos[2] * by, b.pos[1] * by];
    let [x, y, z] = [b.rot[0], b.rot[2], b.rot[1]].map(|a| -(a as f64));
    let turn = DMat3::from_rotation_z(z) * DMat3::from_rotation_x(x) * DMat3::from_rotation_y(y);
    let columns = turn.to_cols_array_2d().map(|c| {
        let c = c.map(|v| v as f32);
        let k = 1.0 / (c[0] * c[0] + c[1] * c[1] + c[2] * c[2]).sqrt();
        c.map(|v| v * k)
    });
    let q = quat32(columns);
    let wide = |v: [f32; 3]| v.map(f64::from);
    // half a capsule's length with its round end, as it is drawn: never shorter than a millimetre
    let reach = ((size[1] as f64).max(0.001) / 2.0 + size[0] as f64) as f32;
    // a file holds numbers its shape has no use for
    let (kind, kept, half) = match b.shape {
        0 => ("sphere", [size[0], 0.0, 0.0], DVec3::splat(size[0] as f64)),
        1 => {
            size.swap(1, 2);
            ("box", size, DVec3::from_array(wide(size)))
        }
        _ => {
            let r = size[0] as f64;
            ("capsule", [size[0], 2.0 * reach - 2.0 * size[0], 0.0], DVec3::new(r, r, reach as f64 - r))
        }
    };
    let radius = round(if b.shape == 1 { half.min_element() } else { half.x }, 6);
    let bone = usize::try_from(b.bone).ok().and_then(|k| model.rig.names.get(k)).and_then(|n| bones.at.get(&**n).copied());
    let mut name = format!("{i:03}_{}", if b.name.is_empty() { "Object" } else { &b.name });
    name.truncate(name.floor_char_boundary(NAMED));
    let mut said = json!({
        "name": name, "bone": bone.map(|k| bones.name(k)), "shape": kind, "size": wide(kept), "type": b.mode,
        "group": b.group, "no_collide": (0..16).filter(|k| b.mask >> k & 1 == 0).collect::<Vec<u32>>(),
        "loc": six(DVec3::from_array(wide(at))), "quat": q.map(|x| round(x as f64, 6)),
    });
    if let Some(k) = bone {
        let l = after32(&undone32(&bones.rest32(k)), &placed32(q, at)).map(|r| r.map(f64::from));
        let (centre, up) = (DVec3::from_array(l.map(|r| r[3])), DVec3::from_array(l.map(|r| r[2])) * half.z);
        said["geom"] = match b.shape {
            0 => json!({"kind": kind, "c": six(centre), "R": radius}),
            1 => {
                let row = |r: usize| l[r].map(|x| round(x, 6));
                json!({"kind": kind, "M": [row(0), row(1), row(2), [0.0, 0.0, 0.0, 1.0]], "half": six(half)})
            }
            _ => json!({"kind": kind, "a": six(centre - up), "b": six(centre + up), "R": radius}),
        };
    }
    Body { bone, moved: matches!(b.mode, 1 | 2), radius, said }
}

/// The physics chains: the trees of simulated bones, each from the root that no simulated bone holds.
fn chains(model: &Model, bones: &Bones, bodies: &[Body]) -> Vec<Value> {
    // the last simulated body of a bone is the one that counts
    let radius: HashMap<usize, f64> = bodies.iter().filter(|b| b.moved).filter_map(|b| Some((b.bone?, b.radius))).collect();
    let moved = |b: &usize| radius.contains_key(b);
    let bone_of = |i: i32| usize::try_from(i).ok().and_then(|i| bodies.get(i)).map(|b| b.bone);
    let (mut locked, mut pairs) = (HashMap::new(), Vec::new());
    for j in &model.pmx.joints {
        let still = j.rot_lo.iter().chain(&j.rot_hi).all(|a| a.abs() < 1e-6);
        let (a, b) = (bone_of(j.body_a), bone_of(j.body_b));
        if let Some(last) = b.or(a) {
            locked.insert(last, still);
        }
        if let (Some(Some(a)), Some(Some(b))) = (a, b)
            && moved(&a)
            && moved(&b)
        {
            pairs.push((a, b));
        }
    }
    let mut roots: Vec<usize> = radius.keys().copied().filter(|b| !bones.parent[*b].as_ref().is_some_and(moved)).collect();
    roots.sort_unstable_by_key(|b| bones.name(*b));

    let mut root_of = HashMap::new();
    let mut out: Vec<Value> = Vec::with_capacity(roots.len());
    for &root in &roots {
        let (mut order, mut parents, mut stack) = (Vec::new(), Vec::new(), vec![(root, -1i64)]);
        while let Some((b, from)) = stack.pop() {
            let here = order.len() as i64;
            order.push(b);
            parents.push(from);
            root_of.insert(b, root);
            stack.extend(bones.children[b].iter().rev().filter(|c| moved(c)).map(|c| (*c, here)));
        }
        let first = &order[..order.len().min(3)];
        let words = std::iter::once(bones.name(root))
            .chain(first.iter().map(|b| bones.jp[*b]))
            .chain(first.iter().map(|b| bones.name(*b)));
        let mut seen = HashSet::new();
        let branching = parents.iter().any(|p| !seen.insert(*p));
        let links = parents.iter().enumerate().filter(|(_, p)| **p >= 0);
        let length: f64 = links.map(|(i, p)| (bones.head(order[i]) - bones.head(order[*p as usize])).length()).sum();
        let ends: Vec<[f64; 3]> = order.iter().map(|b| six(end(bones, *b, &moved))).collect();
        out.push(json!({
            "family": families::classify(words), "root": bones.name(root), "anchor": bones.parent[root].map(|b| bones.name(b)),
            "bones": order.iter().map(|b| bones.name(*b)).collect::<Vec<_>>(), "parents": parents, "ends": ends,
            "branching": branching, "body_radius": order.iter().map(|b| radius[b]).collect::<Vec<_>>(),
            "locked_joints": order.iter().filter(|b| locked.get(&Some(**b)) == Some(&true)).count(),
            "length": round(length, 4),
        }));
    }
    // a joint between bodies of two chains ties them sideways
    let mut ties: HashMap<usize, BTreeSet<&str>> = HashMap::new();
    for (a, b) in pairs {
        let (a, b) = (root_of[&a], root_of[&b]);
        if a != b {
            ties.entry(a).or_default().insert(bones.name(b));
            ties.entry(b).or_default().insert(bones.name(a));
        }
    }
    for (root, c) in roots.iter().zip(&mut out) {
        if let Some(t) = ties.get(root) {
            c["ties"] = json!(t);
        }
    }
    out
}

/// The rest end of a chain bone's segment: the head of its simulated child; a leaf ends at its tail when its chain's
/// bones are connected (or it is alone), else it goes on in its chain's last direction.
fn end(bones: &Bones, b: usize, moved: &dyn Fn(&usize) -> bool) -> DVec3 {
    if let Some(c) = bones.children[b].iter().find(|c| moved(c)) {
        return bones.head(*c);
    }
    let up = |b: usize| bones.parent[b].filter(|p| moved(p));
    let mut links = std::iter::successors(Some(b), |b| up(*b)).filter_map(|b| Some((b, up(b)?)));
    match up(b) {
        Some(p) if !links.all(|(c, p)| (bones.head(c) - bones.tail(p)).length() < 1e-3) => bones.head(b) * 2.0 - bones.head(p),
        _ => bones.tail(b),
    }
}

/// Every morph: those that are shape keys, then the file's panels in the order the importer keeps the kinds.
fn morphs(model: &Model, keys: &[&str]) -> Vec<Value> {
    let kind = |o: &Offsets| match o {
        Offsets::Vertex(_) => Some(0),
        Offsets::Bone(_) => Some(1),
        Offsets::Material(_) => Some(2),
        Offsets::Group(_) => Some(3),
        Offsets::Uv(..) => Some(4),
        Offsets::Flip(_) | Offsets::Impulse(_) => None,
    };
    let of: HashMap<&str, (usize, u8)> = std::iter::zip(&model.morphs, &model.pmx.morphs)
        .filter_map(|(n, m)| Some((&**n, (kind(&m.offsets)?, m.panel))))
        .collect();
    let mut rest: Vec<&str> = model.morphs.iter().map(|n| &**n).filter(|n| of.contains_key(n)).collect();
    rest.sort_by_key(|n| of[n].0);
    let is_key: HashSet<&str> = keys.iter().copied().collect();
    let names = keys.iter().copied().chain(rest.into_iter().filter(|n| !is_key.contains(n)));
    names
        .map(|n| {
            let (k, p) = of.get(n).copied().unwrap_or((0, 4));
            let panel = ["system", "eyebrow", "eye", "mouth"].get(p as usize).unwrap_or(&"other");
            let kind = ["vertex", "bone", "material", "group", "uv"][k];
            json!({"name": n, "panel": panel, "kind": kind, "shape_key": is_key.contains(n)})
        })
        .collect()
}

/// Lengths and heights of the rest pose, in metres.
fn measures(model: &Model, bones: &Bones, map: &HashMap<&str, usize>) -> Map<String, Value> {
    let mut out = Map::new();
    let mut put = |k: &str, v: f64| {
        out.entry(k).or_insert_with(|| json!(round(v, 4)));
    };
    let places = &model.mesh.positions;
    if !places.is_empty() {
        let far = (glam::Vec3::INFINITY, glam::Vec3::NEG_INFINITY);
        let (lo, hi) = places.iter().fold(far, |(lo, hi), p| (lo.min((*p).into()), hi.max((*p).into())));
        let (lo, hi) = (lo.as_dvec3() * bones.size, hi.as_dvec3() * bones.size);
        put("top", hi.z);
        put("bottom", lo.z);
        put("width", hi.x - lo.x);
        put("depth", hi.y - lo.y);
    }
    let bone = |stem: &str, side: &str| map.get(&*format!("{stem}.{side}")).copied();
    let head = |stem: &str, side: &str| bone(stem, side).map(|b| bones.head(b));
    let mean = |v: &[Option<f64>; 2]| {
        let n = v.iter().flatten().count();
        (n > 0).then(|| v.iter().flatten().sum::<f64>() / n as f64)
    };
    for (key, a, b) in PAIRS {
        if let Some(v) = mean(&["L", "R"].map(|s| Some((head(a, s)? - head(b, s)?).length()))) {
            put(key, v);
        }
    }
    for side in ["L", "R"] {
        let tip = head("middle_tip", side).or_else(|| bone("middle3", side).map(|b| bones.tail(b)));
        if let (Some(w), Some(tip)) = (head("wrist", side), tip) {
            put("hand", (tip - w).length());
        }
    }
    let heights = [("eye_height", "eye"), ("hip_height", "leg"), ("knee_height", "knee"), ("ankle_height", "ankle"), ("shoulder_height", "arm")];
    for (key, stem) in heights {
        if let Some(v) = mean(&["L", "R"].map(|s| Some(head(stem, s)?.z))) {
            put(key, v);
        }
    }
    if let (Some(l), Some(r)) = (head("arm", "L"), head("arm", "R")) {
        put("shoulder_width", (l - r).length());
    }
    if let Some(b) = map.get("head") {
        put("head_z", bones.head(*b).z);
    }
    out
}

/// What of the model a user of it has to know.
fn quirks(model: &Model, bones: &Bones, rig: &Value, keys: bool) -> Vec<String> {
    let mut out = Vec::new();
    let odd: Vec<&String> = model.mesh.vertex_groups.iter().filter(|g| !bones.at.contains_key(&***g)).collect();
    if !odd.is_empty() {
        let (stem, n) = (&model.stem, odd.len());
        out.push(format!("{stem}_mesh: {n} vertex groups are not bones ({}); skip them when reading skin weights", some(&odd, 4)));
    }
    let missing: Vec<&str> = rig["missing_required"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    if !missing.is_empty() && rig["kind"] == "character" {
        out.push(format!("missing standard bones: {}", some(&missing, missing.len())));
    }
    let nameless: Vec<&str> = (0..bones.all.len()).filter(|b| bones.jp[*b].is_empty() && !bones.helper(*b)).map(|b| bones.name(b)).collect();
    if !nameless.is_empty() {
        out.push(format!("{} bones have no PMX name ({})", nameless.len(), some(&nameless, 4)));
    }
    let chains = rig["chains"].as_array().map_or(&[][..], Vec::as_slice);
    let locked = |c: &&Value| c["locked_joints"] != 0;
    let n: u64 = chains.iter().filter_map(|c| c["locked_joints"].as_u64()).sum();
    if n > 0 {
        let families: BTreeSet<&str> = chains.iter().filter(locked).filter_map(|c| c["family"].as_str()).collect();
        let families: Vec<&str> = families.into_iter().collect();
        out.push(format!(
            "{n} physics joints have zero angular range (fully locked) in: {}; Bullet treats those chains as near-rigid sticks",
            some(&families, families.len())
        ));
    }
    let branching: Vec<&str> = chains.iter().filter(|c| c["branching"] == true).filter_map(|c| c["root"].as_str()).collect();
    if !branching.is_empty() {
        out.push(format!("some physics chains branch: {}", some(&branching, branching.len())));
    }
    let mut lost: Vec<&String> = model.materials.relinked.iter().chain(&model.materials.missing).collect();
    if !lost.is_empty() {
        lost.sort_by_key(|n| n.to_ascii_lowercase());
        out.push(format!("{} texture files are missing ({})", lost.len(), some(&lost, 4)));
    }
    if !keys {
        out.push("no shape keys: facial expressions are bone or material morphs only".into());
    }
    out
}

/// The description of the model in `path`, `scale` metres a unit of the file.
pub fn describe(path: &Path, scale: f64) -> Result<Value> {
    let bytes = std::fs::read(path).with_context(|| format!("{}", path.display()))?;
    let plain = Member { name: "model".into(), ..Member::default() };
    let palette = mk_base::palette::of(&toml::Table::new())?;
    let (model, hash) = rayon::join(|| Importer::default().model(&plain, path, &palette), || sha1(&bytes));
    let model = model?;
    let bones = Bones::new(&model, scale / SCALE);
    let file = &model.pmx;

    let semantic = bonemap::build_map(bones.all.iter().zip(&bones.jp).map(|(b, jp)| (&*b.name, *jp)));
    let map: HashMap<&str, usize> = semantic.iter().map(|(s, b)| (&**s, bones.at[&**b])).collect();
    let mut rig = json!({
        "schema": SCHEMA, "scale": scale,
        "source": {"path": path, "sha1": hash, "name_j": file.name, "name_e": file.name_en},
        "comment": file.comment.replace('\r', "").chars().take(4000).collect::<String>(),
        "map": semantic.iter().map(|(s, b)| (s.clone(), json!(b))).collect::<Map<_, _>>(),
        "missing": bonemap::all_semantic().iter().filter(|s| !map.contains_key(&***s)).collect::<Vec<_>>(),
        "missing_required": bonemap::REQUIRED.iter().filter(|s| !map.contains_key(**s)).collect::<Vec<_>>(),
    });
    let whole = ["head", "arm.L", "arm.R", "leg.L", "leg.R"].iter().all(|s| map.contains_key(s));
    rig["kind"] = json!(if whole { "character" } else { "prop" });

    let mut table = Map::with_capacity(bones.all.len());
    for (i, b) in bones.all.iter().enumerate() {
        let said = json!({"jp": bones.jp[i], "parent": b.parent, "head": six(bones.head(i)), "tail": six(bones.tail(i)),
                          "deform": b.use_deform, "helper": bones.helper(i)});
        table.insert(b.name.clone(), said);
    }
    // helper bones: a share of another bone's rotation (or move)
    for (name, b) in model.rig.names.iter().zip(&file.bones) {
        let Some(g) = &b.grant else { continue };
        if let Some(from) = usize::try_from(g.parent).ok().and_then(|p| model.rig.names.get(p)) {
            table[&**name]["grant"] = json!({"parent": from, "ratio": round(g.ratio as f64, 6), "rotate": g.rotate, "move": g.shift});
        }
    }
    rig["bones"] = table.into();
    let mut fingers = Map::new();
    for side in ["L", "R"] {
        for (finger, joints) in bonemap::FINGERS {
            let got: Vec<&str> = joints.iter().filter_map(|j| map.get(&*format!("{j}.{side}"))).map(|b| bones.name(*b)).collect();
            if !got.is_empty() {
                fingers.insert(format!("{finger}.{side}"), json!(got));
            }
        }
    }
    rig["fingers"] = fingers.into();

    let mut bodies: Vec<Body> = file.bodies.iter().enumerate().map(|(i, b)| body(i, b, &model, &bones, scale)).collect();
    rig["bodies"] = bodies.iter_mut().map(|b| b.said.take()).collect();
    let moved: HashSet<usize> = bodies.iter().filter(|b| b.moved).filter_map(|b| b.bone).collect();
    let chains = chains(&model, &bones, &bodies);
    let chain_count = chains.len();
    rig["chains"] = chains.into();

    let keys: Vec<&str> = model.mesh.shape_keys.iter().skip(1).map(|(n, _)| &**n).collect();
    let list = morphs(&model, &keys);
    let said = bonemap::morph_map(list.iter().filter_map(|m| m["name"].as_str()));
    rig["morphs"] = said.into_iter().map(|(k, v)| (k.to_string(), json!(v))).collect::<Map<_, _>>().into();
    let morph_count = list.len();
    rig["morph_list"] = list.into();
    rig["measure"] = measures(&model, &bones, &map).into();
    rig["quirks"] = json!(quirks(&model, &bones, &rig, !keys.is_empty()));
    let drawn = |b: &pmx::Body| if b.shape == 0 && b.size[0] <= 0.0 { POINT } else { DRAWN[b.shape.min(2) as usize] };
    let drawn: usize = file.bodies.iter().map(drawn).sum();
    rig["stats"] = json!({
        "bones": bones.all.len(), "bodies": bodies.len(), "dynamic_bodies": moved.len(), "joints": file.joints.len(),
        "chains": chain_count, "morphs": morph_count, "shape_keys": keys.len(), "vertices": model.mesh.positions.len() + drawn,
    });
    Ok(rig)
}

/// The description in a few lines.
pub fn summary(rig: &Value) -> Value {
    let mut families: Map<String, Value> = Map::new();
    for c in rig["chains"].as_array().into_iter().flatten() {
        let name = c["family"].as_str().unwrap_or_default();
        let f = families.entry(name).or_insert_with(|| json!({"chains": 0, "bones": 0, "locked": 0}));
        let bones = c["bones"].as_array().map_or(0, Vec::len) as u64;
        for (k, n) in [("chains", 1), ("bones", bones), ("locked", c["locked_joints"].as_u64().unwrap_or(0))] {
            f[k] = json!(f[k].as_u64().unwrap_or(0) + n);
        }
    }
    let mut expressions: Vec<&String> = rig["morphs"].as_object().into_iter().flat_map(Map::keys).collect();
    expressions.sort_unstable();
    json!({
        "name": title(rig), "stats": rig["stats"], "semantic_bones": rig["map"].as_object().map_or(0, Map::len),
        "missing_required": rig["missing_required"], "families": families, "expressions": expressions,
        "measure": rig["measure"], "quirks": rig["quirks"],
        "comment_chars": rig["comment"].as_str().map_or(0, |c| c.chars().count()),
    })
}

/// The model's name: the Japanese one, or the English.
pub fn title(rig: &Value) -> &Value {
    let j = &rig["source"]["name_j"];
    if j == "" { &rig["source"]["name_e"] } else { j }
}

/// Writes the description as `rig.json` files are written.
pub fn keep(rig: &Value, out: &Path) -> Result<PathBuf> {
    make_room(out)?;
    crate::common::write(out, mk_base::pyjson::dumps(rig, KEPT)?)?;
    Ok(out.to_path_buf())
}
