//! A character file as a part of the scene: what the cast's maker and the part's dump leave (docs/native_build.md, "Parts
//! and the part maker"), made from the PMX itself. Grade A for the mesh's topology, order, positions, weights and names,
//! B for matrices and normals; what the importer makes of a file was found from recorded parts, never from its source.
//!
//! [`Importer::member`] makes one `[[cast]]` member. The heavy half (the mesh, the capture, the materials) is one
//! [`Model`] a file and paint, shared by every member made of it; the names, places and constraints are the member's own.
//! [`folder::write`] writes the part as the part maker's folder.
//!
//! Where a part made here is not the recorded one, by choice: the binding's names (`mmd_bind.<i>`, an address of the
//! run in the add-on), and what a model appended from the add-on's import cache keeps of having been a file's
//! (`is_override_data`, the order its datablocks were made in).

pub mod armature;
pub mod bounds;
pub mod folder;
pub mod lit;
pub mod material;
pub mod mesh;
pub mod morphs;
pub mod normals;
pub mod template;
pub mod toons;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Context, Result, bail};
use mk_base::palette::Palette;
use mkr_rig::scene::{
    Armature, Bag, Collection, Constraint, Fragment, IdRef, LayerCollection, Material, MaterialSlot, Mesh, Modifier, Object,
    PartCollection, Pose, PoseBone, Props, Val,
};
use serde_json::{Map, Value, json};

use crate::pmx;
use armature::Rig;
pub use material::Paint;
use mk_scene::MeshData;
use mk_scene::part::{Lit, Part, PartMeta};

/// One `[[cast]]` entry's words that the maker reads.
#[derive(Debug, Clone, Default)]
pub struct Member {
    pub name: String,
    pub armature: Option<String>,
    pub parent: Option<String>,
    pub at: [f64; 3],
    /// Degrees about the vertical.
    pub yaw: f64,
    pub materials: Vec<(String, Paint)>,
}

impl Member {
    /// The entry as a table of the project's.
    pub fn from_table(t: &Value) -> Result<Member> {
        let name = t["name"].as_str().context("cast: a member without a name")?.to_string();
        let text = |k: &str| t[k].as_str().map(Into::into);
        match t["physics"].as_str().unwrap_or("mk") {
            "mk" | "none" => {}
            "bullet" => bail!(
                "cast '{name}': physics = \"bullet\" needs Blender's rigid bodies, which mk no longer uses; \"mk\" moves the hair and \
                 skirt with mk's own solver, \"none\" leaves them still"
            ),
            w => bail!("cast '{name}': physics = \"{w}\": it is \"mk\" or \"none\""),
        }
        let mut at = [0.0; 3];
        if let Some(p) = t["at"].as_array() {
            for (a, v) in at.iter_mut().zip(p) {
                *a = v.as_f64().with_context(|| format!("cast '{name}': at = {}", t["at"]))?;
            }
        }
        let mut materials = Vec::new();
        for (m, ch) in t["materials"].as_object().into_iter().flatten() {
            let table = ch.as_object().filter(|c| {
                !c.is_empty() && c.keys().all(|k| matches!(&**k, "color" | "tint" | "hide"))
            });
            let Some(c) = table else { bail!("cast '{name}': materials.{m} = {ch}: give color, tint or hide") };
            let word = |k: &str| c.get(k).map(|v| v.as_str().map_or_else(|| v.to_string(), Into::into));
            let hide = c.get("hide").and_then(Value::as_bool).unwrap_or(false);
            materials.push((m.clone(), Paint { color: word("color"), tint: word("tint"), hide }));
        }
        Ok(Member { armature: text("armature"), parent: text("parent"), at, yaw: t["yaw"].as_f64().unwrap_or(0.0), materials, name })
    }

    /// The root object's name: the member's with a capital.
    pub fn root_name(&self) -> String {
        let mut c = self.name.chars();
        c.next().map(|f| f.to_uppercase().chain(c).collect()).unwrap_or_default()
    }

    pub fn armature_name(&self) -> String {
        self.armature.clone().unwrap_or_else(|| format!("{}_arm", self.root_name()))
    }
}

/// What a file and its paint make, whoever it plays.
pub struct Model {
    pub file: PathBuf,
    /// The names of its datablocks: the file's without its end.
    pub stem: String,
    pub pmx: pmx::Model,
    pub rig: Rig,
    pub mesh: Arc<MeshData>,
    /// The mesh with its probe shapes, for a part's folder (`Importer::new`).
    pub dump: Option<mesh::Rest>,
    pub materials: material::Materials,
    pub morphs: Vec<String>,
    pub uv: Vec<morphs::UvMorph>,
    /// Morphs that are more than shape keys: any, and the model is bound to a row of sliders.
    pub bound: usize,
    /// The capture's arrays and the mesh's record of them.
    pub geometry: lit::Geometry,
}

/// A file read once: its place, its size and when it was written, its paint, and whether its morphs get sliders.
type Key = (PathBuf, u64, Option<std::time::SystemTime>, Vec<(String, Paint)>, String, bool);

/// Makes members, each file once.
#[derive(Default)]
pub struct Importer {
    made: Mutex<HashMap<Key, Arc<OnceLock<Result<Arc<Model>, String>>>>>,
    /// Whether the meshes hold the probe shapes a reader of the part's folder wants (`mesh::Rest::probes`).
    probes: bool,
    /// The project's folder: an image in it is recorded by its place there too.
    project: Option<PathBuf>,
}

impl Importer {
    pub fn new(project: Option<PathBuf>, probes: bool) -> Importer {
        Importer { probes, project, ..Importer::default() }
    }

    /// The model in `file` as `member` paints it.
    pub fn model(&self, member: &Member, file: &Path, colours: &Palette) -> Result<Arc<Model>> {
        self.make(member, file, colours, true)
    }

    /// The model in `file` as it is, its morphs plain shape keys with no sliders: a prop's.
    pub fn unbound(&self, name: &str, file: &Path) -> Result<Arc<Model>> {
        let none = mk_base::palette::of(&toml::Table::new())?;
        self.make(&Member { name: name.into(), ..Member::default() }, file, &none, false)
    }

    fn make(&self, member: &Member, file: &Path, colours: &Palette, bind: bool) -> Result<Arc<Model>> {
        let stat = std::fs::metadata(file).with_context(|| format!("{}", file.display()))?;
        // a paint may name a slot of the palette
        let palette = if member.materials.is_empty() { String::new() } else { format!("{:?}", colours.slots().collect::<Vec<_>>()) };
        let key = (file.to_path_buf(), stat.len(), stat.modified().ok(), member.materials.clone(), palette, bind);
        let slot = self.made.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_default().clone();
        let made = slot.get_or_init(|| {
            Model::new(member, file, colours, self.project.as_deref(), self.probes, bind)
                .map(Arc::new)
                .map_err(|e| format!("{e:#}"))
        });
        match made {
            Ok(m) => Ok(m.clone()),
            Err(e) => bail!("{e}"),
        }
    }

    /// The part of one cast member made of the PMX `file`.
    pub fn member(&self, member: &Member, file: &Path, colours: &Palette) -> Result<Part> {
        Ok(self.model(member, file, colours)?.part(member))
    }
}

impl Model {
    fn new(member: &Member, file: &Path, colours: &Palette, project: Option<&Path>, probes: bool, bind: bool) -> Result<Model> {
        let mut pmx = crate::read(file)?;
        let place = parents_first(&mut pmx);
        let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let morph_names = morphs::names(&pmx);
        let bound = if bind { morphs::beyond_shapes(&pmx) } else { 0 };
        let mut uv = if bound > 0 { morphs::uv_morphs(&pmx, &morph_names) } else { Vec::new() };
        let uv_groups = uv.iter_mut().flat_map(|m| std::mem::take(&mut m.groups)).collect();
        let rig = armature::build(&pmx);
        let extra = mesh::Extra { morph_names: &morph_names, uv_groups };
        // a group is its bone's; a bone the file gives no name leaves its group one of its own
        let groups: Vec<String> = place
            .iter()
            .map(|&b| if pmx.bones[b].name.is_empty() { "Group".into() } else { rig.names[b].clone() })
            .collect();
        let built = mesh::build(&pmx, &stem, &groups, extra, probes);
        let warped = uv.iter().any(|m| m.warped());
        let (materials, geometry) = rayon::join(
            || {
                let paints = &member.materials;
                material::build(&member.name, &pmx, file, project, &built.over, &morph_names, bound > 0, paints, colours)
            },
            || lit::geometry(&built.mesh, &built.fans, &rig, pmx.add_uv_count > 0, warped),
        );
        let materials = materials?;
        let mut mesh = built.mesh;
        mesh.material_names = materials.names.clone();
        let dump = probes.then(|| mesh.clone());
        Ok(Model {
            file: file.to_path_buf(),
            stem,
            materials,
            rig,
            mesh: Arc::new(mesh.into_scene()),
            dump,
            morphs: morph_names,
            uv,
            bound,
            geometry,
            pmx,
        })
    }

    /// The part of one member.
    pub fn part(&self, member: &Member) -> Part {
        let (root, arm) = (member.root_name(), member.armature_name());
        let body = format!("{root}_mesh0");
        let bound = (self.bound > 0).then(|| {
            let who = morphs::Names { root: &root, arm: &arm };
            morphs::bind(&self.pmx, &self.morphs, who, &self.rig, &self.uv, &self.materials.names, &self.materials.binds)
        });

        let yaw = member.yaw.to_radians() as f32 as f64;
        let at = member.at.map(|x| x as f32 as f64);
        let (s, c) = yaw.sin_cos();
        let (s, c) = (s as f32 as f64, c as f32 as f64);
        // the binding evaluates the scene; without it nothing has, and the merge places every object
        let world = if bound.is_some() {
            [c, -s, 0.0, at[0], s, c, 0.0, at[1], 0.0, 0.0, 1.0, at[2], 0.0, 0.0, 0.0, 1.0]
        } else {
            UNIT
        };

        let mut objects = Vec::with_capacity(5);
        let mut o = object(&root, "EMPTY", None, member.parent.as_deref(), world);
        o.location = at;
        o.rotation_euler = [0.0, 0.0, yaw];
        o.custom.0.set("mmd_tools_version", "4.5.13");
        o.custom_defaults.0.set("mmd_tools_version", "");
        objects.push(o);
        if let Some(b) = &bound {
            let mut o = object(morphs::DUMMY, "ARMATURE", Some(morphs::DUMMY), Some(morphs::SLIDERS), world);
            o.hide_render = true;
            let mut p = pose(&b.dummy, morphs::DUMMY, &[]);
            for (b, (place, turn)) in p.bones.iter_mut().zip(&b.dummy_pose) {
                b.location = place.map(|x| x as f32 as f64);
                b.rotation_quaternion = turn.map(|x| x as f32 as f64);
            }
            o.pose = Some(p);
            objects.push(o);
            let mut o = object(morphs::SLIDERS, "MESH", Some(morphs::SLIDERS), Some(&root), world);
            o.hide_render = true;
            objects.push(o);
        }
        let mut o = object(&arm, "ARMATURE", Some(&self.stem), Some(&root), world);
        o.pose = Some(pose(&self.rig, &arm, bound.as_ref().map_or(&[], |b| &b.cons)));
        objects.push(o);
        let mut o = object(&body, "MESH", Some(&self.stem), Some(&arm), world);
        o.material_slots =
            self.materials.names.iter().map(|m| MaterialSlot { link: "DATA".into(), material: Some(m.clone()) }).collect();
        o.modifiers.push(armature_modifier(&arm));
        if let Some(b) = &bound {
            if !b.modifiers.is_empty() {
                o.modifiers[0].props.0.set("is_active", false);
            }
            o.modifiers.extend(b.modifiers.iter().cloned());
        }
        objects.push(o);
        objects[1..].sort_by(|a, b| a.name.cmp(&b.name));

        let armature = |name: &str, r: &Rig| Armature {
            name: name.into(),
            pose_position: "POSE".into(),
            bones: r.bones.clone(),
            collections: r.collections.clone(),
            custom: Props::default(),
            custom_ranges: HashMap::new(),
            custom_defaults: Props::default(),
        };
        let mesh = |name: &str, keys: &str, vertices, materials| Mesh {
            name: name.into(),
            shape_keys: Some(keys.into()),
            vertices,
            materials,
            custom: Props::default(),
            custom_ranges: HashMap::new(),
            custom_defaults: Props::default(),
        };
        let materials: Vec<Option<String>> = self.materials.names.iter().cloned().map(Some).collect();
        let mut scene = Fragment {
            armatures: vec![armature(&self.stem, &self.rig)],
            meshes: vec![mesh(&self.stem, "Key", self.mesh.positions.len(), materials)],
            shape_keys: vec![morphs::shape_keys(&self.mesh, &self.stem, bound.is_some())],
            materials: self
                .materials
                .names
                .iter()
                .map(|n| Material {
                    name: n.clone(),
                    use_nodes: true,
                    custom: Props::default(),
                    custom_ranges: HashMap::new(),
                    custom_defaults: Props::default(),
                })
                .collect(),
            node_groups: self.materials.groups.iter().map(|g| g.to_string()).collect(),
            ..Default::default()
        };
        let mut meshes = Vec::new();
        let mut made = vec![body.clone(), arm.clone(), root.clone()];
        let mut lit_meshes = Vec::new();
        if let Some(b) = bound {
            scene.armatures.insert(0, armature(morphs::DUMMY, &b.dummy));
            scene.meshes.insert(0, mesh(morphs::SLIDERS, "Key.001", 0, Vec::new()));
            let empty = MeshData {
                shape_keys: b.sliders.blocks.iter().map(|k| (k.name.clone(), Vec::new())).collect(),
                deform_offsets: vec![0],
                face_offsets: vec![0],
                ..Default::default()
            };
            scene.shape_keys.insert(0, b.sliders);
            meshes.push((morphs::SLIDERS.to_string(), Arc::new(empty)));
            lit_meshes.push(lit::empty_record(morphs::SLIDERS));
            scene.anim = b.anim;
            scene.fcurves = b.fcurves;
            made.extend([morphs::SLIDERS.to_string(), morphs::DUMMY.to_string()]);
        }
        meshes.push((body.clone(), self.mesh.clone()));
        lit_meshes.push(self.geometry.record(&body, &arm, &self.materials.names));
        scene.collections.push(PartCollection {
            collection: Collection {
                name: "Cast".into(),
                children: Vec::new(),
                objects: made.clone(),
                hide_render: false,
                hide_viewport: false,
                hide_select: false,
            },
            own: false,
            layer_collection: Some(LayerCollection {
                exclude: false,
                hide_viewport: false,
                holdout: false,
                indirect_only: false,
            }),
        });

        let order = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let pair = |a: &str, b: &str| if self.bound > 0 { order(&[a, b]) } else { order(&[a]) };
        let report = json!({
            "textures_relinked": self.materials.relinked, "textures_missing": self.materials.missing,
            "textures_unread": self.materials.unread,
            "bound_morphs": self.bound, "materials": self.materials.painted,
        });
        let id = |n: &str| json!({"$id": ["objects", n]});
        let meta = PartMeta {
            kind: "model".into(),
            name: member.name.clone(),
            root: Some(root.clone()),
            root_world: Some(world),
            order: vec![
                ("objects".into(), made),
                ("armatures".into(), pair(&self.stem, morphs::DUMMY)),
                ("meshes".into(), pair(&self.stem, morphs::SLIDERS)),
                ("shape_keys".into(), pair("Key", "Key.001")),
                ("materials".into(), self.materials.names.clone()),
                ("node_groups".into(), scene.node_groups.clone()),
            ],
            images: self
                .materials
                .images
                .iter()
                .map(|(n, r)| (n.clone(), r["file"].as_str().filter(|_| !self.materials.pictures.iter().any(|p| p.0 == *n)).map(Into::into)))
                .collect(),
            material_ids: self.materials.ids.clone(),
            returns: json!({"$tuple": [id(&root), id(&arm), [id(&body)], report.clone()]}),
            report,
            ..Default::default()
        };
        let mut objs = Map::new();
        for o in &objects {
            objs.insert(o.name.clone(), lit::object_record(o));
        }
        let groups = template::get()
            .groups
            .iter()
            .filter(|(g, _)| self.materials.groups.iter().any(|x| *x == g.as_str()))
            .map(|(g, v)| {
                let mut v = v.clone();
                v["anim"] = json!([]);
                v["keyed"] = json!([]);
                (g.clone(), v)
            })
            .collect();
        scene.objects = objects;
        let lit = Lit {
            meshes: lit_meshes,
            objects: objs,
            materials: self.materials.docs.clone(),
            groups,
            images: self.materials.images.clone(),
            node_objects: Vec::new(),
            pictures: self.materials.pictures.clone(),
            blob: self.geometry.blob.clone().into(),
        };
        Part { meta, scene, meshes, lit: Some(Arc::new(lit)), ..Default::default() }
    }
}

/// `0..n` with each item after those it `needs`: one that comes too early waits, and follows as soon as what it waits for
/// is placed.
pub(crate) fn settled<I: Iterator<Item = usize>>(n: usize, needs: impl Fn(usize) -> I) -> Vec<usize> {
    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut waiting = vec![Vec::new(); n];
    let mut todo = Vec::new();
    for first in 0..n {
        todo.push(first);
        while let Some(i) = todo.pop() {
            if let Some(b) = needs(i).find(|b| !placed[*b]) {
                waiting[b].push(i);
                continue;
            }
            placed[i] = true;
            order.push(i);
            todo.extend(waiting[i].drain(..).rev());
        }
    }
    // a ring waits for itself: as it stands
    order.extend((0..n).filter(|i| !placed[*i]));
    order
}

/// The other bone `b` names, of `n`.
pub(crate) fn other(n: usize, i: usize, b: i32) -> Option<usize> {
    usize::try_from(b).ok().filter(|b| *b < n && *b != i)
}

/// Puts each bone after its parent, as Blender makes them. Every index of a bone follows but the vertices': their groups
/// stay in the file's order, which is returned (each group's bone).
fn parents_first(m: &mut pmx::Model) -> Vec<usize> {
    let n = m.bones.len();
    let parent = |i: usize| other(n, i, m.bones[i].parent);
    if (0..n).all(|i| parent(i).is_none_or(|p| p < i)) {
        return (0..n).collect();
    }
    let order = settled(n, |i| parent(i).into_iter());
    let mut to = vec![-1i32; n];
    for (k, &i) in order.iter().enumerate() {
        to[i] = k as i32;
    }
    let new = |i: &mut i32| {
        if let Some(t) = usize::try_from(*i).ok().and_then(|k| to.get(k)) {
            *i = *t;
        }
    };
    let mut bones: Vec<Option<pmx::Bone>> = std::mem::take(&mut m.bones).into_iter().map(Some).collect();
    m.bones = order.iter().filter_map(|&i| bones[i].take()).collect();
    for b in &mut m.bones {
        new(&mut b.parent);
        if let pmx::Tail::Bone(t) = &mut b.tail {
            new(t);
        }
        if let Some(g) = &mut b.grant {
            new(&mut g.parent);
        }
        if let Some(ik) = &mut b.ik {
            new(&mut ik.target);
            ik.links.iter_mut().for_each(|l| new(&mut l.bone));
        }
    }
    for mo in &mut m.morphs {
        if let pmx::Offsets::Bone(o) = &mut mo.offsets {
            o.iter_mut().for_each(|o| new(&mut o.0));
        }
    }
    for f in &mut m.frames {
        for i in &mut f.items {
            if let pmx::Item::Bone(b) = i {
                new(b);
            }
        }
    }
    m.bodies.iter_mut().for_each(|b| new(&mut b.bone));
    to.into_iter().map(|t| t as usize).collect()
}

const UNIT: [f64; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// The custom property that says what an object is to the model.
const MMD_TYPE: &str = "mmd_type";

/// An object of the collection `Cast` at its parent's place.
fn object(name: &str, kind: &str, data: Option<&str>, parent: Option<&str>, world: [f64; 16]) -> Object {
    // how a stage finds the sliders; `props` stay empty, for the merge to fill
    let mut custom = Props::default();
    if [morphs::SLIDERS, morphs::DUMMY].contains(&name) {
        custom.0.set(MMD_TYPE, "PLACEHOLDER");
    }
    Object {
        name: name.into(),
        kind: kind.into(),
        data: data.map(Into::into),
        parent: parent.map(Into::into),
        parent_type: "OBJECT".into(),
        parent_bone: String::new(),
        parent_vertices: [0; 3],
        in_scene: true,
        collections: vec!["Cast".into()],
        material_slots: Vec::new(),
        rotation_mode: "XYZ".into(),
        location: [0.0; 3],
        rotation_euler: [0.0; 3],
        rotation_quaternion: [1.0, 0.0, 0.0, 0.0],
        rotation_axis_angle: [0.0, 0.0, 1.0, 0.0],
        scale: [1.0; 3],
        delta_location: [0.0; 3],
        delta_rotation_euler: [0.0; 3],
        delta_rotation_quaternion: [1.0, 0.0, 0.0, 0.0],
        delta_scale: [1.0; 3],
        matrix_parent_inverse: UNIT,
        matrix_world: world,
        hide_render: false,
        hide_viewport: false,
        constraints: Vec::new(),
        modifiers: Vec::new(),
        pose: None,
        custom,
        custom_ranges: HashMap::new(),
        custom_defaults: Props::default(),
        props: Props::default(),
    }
}

fn object_id(name: &str) -> Val {
    IdRef { id_type: "OBJECT".into(), name: name.into(), library: None }.into()
}

fn armature_modifier(arm: &str) -> Modifier {
    let mut m = template::get().modifiers["ARMATURE"].clone();
    m.props.0.set("object", object_id(arm));
    m
}

fn pose(rig: &Rig, arm: &str, more: &[(usize, armature::Con)]) -> Pose {
    let own: Bag = [("ik_solver", "LEGACY".into()), ("ik_param", Val::Null), ("bones", Val::List(Vec::new().into()))]
        .into_iter()
        .collect();
    // the record keeps a private index of its bones: it is made by reading one
    let mut pose: Pose = serde_json::from_value(Val::Map(own).to_json()).expect("an empty pose");
    pose.bones = rig
        .bones
        .iter()
        .zip(&rig.pose)
        .map(|(b, p)| {
            const PI: f64 = std::f32::consts::PI as f64;
            let limited = p.ik_limit.is_some();
            let (lo, hi) = p.ik_limit.unwrap_or(([-PI; 3], [PI; 3]));
            PoseBone {
                name: b.name.clone(),
                rotation_mode: "QUATERNION".into(),
                location: [0.0; 3],
                rotation_quaternion: [1.0, 0.0, 0.0, 0.0],
                rotation_euler: [0.0; 3],
                rotation_axis_angle: [0.0, 0.0, 1.0, 0.0],
                scale: [1.0; 3],
                lock_ik_x: false,
                lock_ik_y: false,
                lock_ik_z: false,
                use_ik_limit_x: limited,
                use_ik_limit_y: limited,
                use_ik_limit_z: limited,
                ik_min_x: lo[0],
                ik_max_x: hi[0],
                ik_min_y: lo[1],
                ik_max_y: hi[1],
                ik_min_z: lo[2],
                ik_max_z: hi[2],
                ik_stiffness_x: 0.0,
                ik_stiffness_y: 0.0,
                ik_stiffness_z: 0.0,
                ik_stretch: 0.0,
                use_ik_rotation_control: false,
                use_ik_linear_control: false,
                ik_rotation_weight: 0.0,
                ik_linear_weight: 0.0,
                constraints: stack(p.constraints.iter(), arm),
                mmd_bone: Some(p.mmd.clone()),
                custom: Props::default(),
                custom_ranges: HashMap::new(),
                custom_defaults: Props::default(),
            }
        })
        .collect();
    let mut touched: Vec<usize> = more.iter().map(|m| m.0).collect();
    touched.sort_unstable();
    touched.dedup();
    for i in touched {
        let mine = rig.pose[i].constraints.iter().chain(more.iter().filter(|m| m.0 == i).map(|m| &m.1));
        pose.bones[i].constraints = stack(mine, arm);
    }
    pose
}

/// A bone's constraints; the last is the active one.
fn stack<'a>(cons: impl Iterator<Item = &'a armature::Con>, arm: &str) -> Vec<Constraint> {
    let mut out: Vec<Constraint> = cons
        .map(|c| {
            let t = &template::get().constraints[c.template];
            let limit = t.kind == "LIMIT_ROTATION";
            let target = (!limit).then(|| if c.dummy { morphs::DUMMY } else { arm });
            let mut p = t.props.clone();
            for (k, v) in &c.set {
                p.0.set(k, if *k == "pole_target" { object_id(arm) } else { v.clone() });
            }
            p.0.set("name", &*c.name);
            p.0.set("type", &*t.kind);
            p.0.set("mute", t.mute);
            p.0.set("enabled", !t.mute);
            p.0.set("active", false);
            p.0.set("influence", t.influence);
            if let Some(o) = target {
                p.0.set("target", object_id(o));
                p.0.set("subtarget", &*c.subtarget);
            }
            Constraint {
                kind: t.kind.clone(),
                name: c.name.clone(),
                mute: t.mute,
                influence: t.influence,
                target: target.map(Into::into),
                subtarget: c.subtarget.clone(),
                props: p,
            }
        })
        .collect();
    if let Some(c) = out.last_mut() {
        c.props.0.set("active", true);
    }
    out
}
