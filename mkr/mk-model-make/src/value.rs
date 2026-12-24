//! A part as a shape file sees it (`part.py`'s records and dicts) and as Rust has it.

use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DVec2, DVec3};
use mk_geo::geo::Faces;
use mk_model_core::layers::{Cloth, Driver, Fold, Layers, Measured};
use mk_model_core::part::*;
use mk_shape::lang::{Array, Dict, Value};

// ---------------------------------------------------------------------------------------------------- reading
/// A record or a dict with text keys, and its name in messages.
struct Table {
    of: Value,
    what: String,
}

fn numbers(v: &Value, what: &str) -> Result<Vec<f64>> {
    if v.is_none() { Ok(Vec::new()) } else { v.numbers(what).map_err(|e| anyhow!("{e}")) }
}

fn point(v: &Value, what: &str) -> Result<DVec3> {
    v.point::<3>(what).map(Into::into).map_err(|e| anyhow!("{e}"))
}

fn points(v: &Value, what: &str) -> Result<Vec<DVec3>> {
    let v = Array::of(v).map_err(|e| anyhow!("{what}: {e}"))?;
    ensure!(v.size() == 0 || (v.rank() == 2 && v.shape()[1] == 3), "{what} must be (n, 3), got {:?}", v.shape());
    Ok(v.to_floats().chunks_exact(3).map(DVec3::from_slice).collect())
}

fn items(v: &Value, what: &str) -> Result<Vec<Value>> {
    if v.is_none() { Ok(Vec::new()) } else { v.items().map_err(|e| anyhow!("{what}: {e}")) }
}

fn text(v: &Value, what: &str) -> Result<String> {
    Ok(v.str().ok_or_else(|| anyhow!("{what} is a text, not {}", v.said()))?.to_owned())
}

pub fn faces(v: &Value, what: &str) -> Result<Faces> {
    let mut out = Faces::default();
    match v {
        Value::Array(a) if a.rank() == 2 => a.to_ints().chunks_exact(a.shape()[1].max(1)).for_each(|f| out.push(f.iter().map(|&v| v as u32))),
        v => {
            for f in items(v, what)? {
                out.push(numbers(&f, what)?.into_iter().map(|v| v as u32));
            }
        }
    }
    Ok(out)
}

impl Table {
    fn new(of: &Value, what: impl Into<String>) -> Result<Table> {
        let what = what.into();
        match of {
            Value::Record(_) | Value::Dict(_) => Ok(Table { of: of.clone(), what }),
            v => bail!("{what}: a record is needed, not {}", v.said()),
        }
    }

    fn dict<R>(&self, f: impl FnOnce(&Dict) -> R) -> R {
        match &self.of {
            Value::Record(d) | Value::Dict(d) => f(&d.get()),
            _ => unreachable!("Table::new takes nothing else"),
        }
    }

    /// The value of a key; None for one that is not there.
    fn get(&self, key: &str) -> Value {
        self.dict(|d| d.named(key).cloned()).unwrap_or(Value::None)
    }

    fn at(&self, key: &str) -> String {
        format!("{} {key}", self.what)
    }

    fn text(&self, key: &str) -> Result<String> {
        match self.get(key) {
            Value::None => Ok(String::new()),
            v => text(&v, &self.at(key)),
        }
    }

    fn need(&self, key: &str) -> Result<String> {
        text(&self.get(key), &self.at(key))
    }

    fn number(&self, key: &str) -> Result<f64> {
        self.get(key).number().with_context(|| format!("{} is a number, not {}", self.at(key), self.get(key).said()))
    }

    fn whole(&self, key: &str) -> Result<i64> {
        self.get(key).whole().with_context(|| format!("{} is a whole number, not {}", self.at(key), self.get(key).said()))
    }

    fn flag(&self, key: &str) -> Result<bool> {
        self.get(key).truthy().map_err(|e| anyhow!("{}: {e}", self.at(key)))
    }

    fn vector<const N: usize>(&self, key: &str) -> Result<[f64; N]> {
        self.get(key).point::<N>(&self.at(key)).map_err(|e| anyhow!("{e}"))
    }

    fn point(&self, key: &str) -> Result<DVec3> {
        point(&self.get(key), &self.at(key))
    }

    fn maybe_point(&self, key: &str) -> Result<Option<DVec3>> {
        let v = self.get(key);
        if v.is_none() { Ok(None) } else { point(&v, &self.at(key)).map(Some) }
    }

    fn items(&self, key: &str) -> Result<Vec<Value>> {
        items(&self.get(key), &self.at(key))
    }

    fn texts(&self, key: &str) -> Result<Vec<String>> {
        self.items(key)?.iter().map(|v| text(v, &self.at(key))).collect()
    }

    /// Every record of a list, read.
    fn each<T>(&self, key: &str, read: fn(&Table) -> Result<T>) -> Result<Vec<T>> {
        let named = |v: &Value| {
            let t = Table::new(v, self.at(key))?;
            let name = t.text("name").or_else(|_| t.text("morph"))?;
            read(&Table { what: format!("{} {name}", self.at(key)), ..t })
        };
        self.items(key)?.iter().map(named).collect()
    }

    /// A dict's entries, whose keys are texts.
    fn pairs(&self, key: &str) -> Result<Vec<(String, Value)>> {
        let v = self.get(key);
        if v.is_none() {
            return Ok(Vec::new());
        }
        let t = Table::new(&v, self.at(key))?;
        let all: Vec<(Value, Value)> = t.dict(|d| d.iter().cloned().collect());
        all.into_iter().map(|(k, v)| Ok((text(&k, &t.what)?, v))).collect()
    }
}

fn material(t: &Table) -> Result<Material> {
    Ok(Material {
        name: t.need("name")?,
        name_en: t.text("name_en")?,
        diffuse: t.vector("diffuse")?,
        specular: t.vector("specular")?,
        shininess: t.number("shininess")?,
        ambient: t.vector("ambient")?,
        texture: t.text("texture")?,
        toon: t.text("toon")?,
        sphere: t.text("sphere")?,
        sphere_mode: match t.text("sphere_mode")?.as_str() {
            "" | "none" => SphereMode::None,
            "mul" => SphereMode::Mul,
            "add" => SphereMode::Add,
            other => bail!("{} '{other}' is none of none, mul, add", t.at("sphere_mode")),
        },
        double_sided: t.flag("double_sided")?,
        edge: t.flag("edge")?,
        edge_color: t.vector("edge_color")?,
        edge_size: t.number("edge_size")?,
        drop_shadow: t.flag("drop_shadow")?,
        self_shadow_map: t.flag("self_shadow_map")?,
        self_shadow: t.flag("self_shadow")?,
        alpha_blend: t.flag("alpha_blend")?,
        comment: t.text("comment")?,
    })
}

fn bone(t: &Table) -> Result<Bone> {
    let grant = t.get("grant");
    let grant = if grant.is_none() {
        None
    } else {
        let g = Table::new(&grant, t.at("grant"))?;
        Some(Grant { parent: g.need("parent")?, rotate: g.flag("rotate")?, translate: g.flag("move")?, ratio: g.number("ratio")? })
    };
    let ik = t.get("ik");
    let ik = if ik.is_none() {
        None
    } else {
        let k = Table::new(&ik, t.at("ik"))?;
        let link = |v: &Value| -> Result<IkLink> {
            let l = Table::new(v, k.at("chain"))?;
            let limit = l.items("limit")?;
            let limit = match limit.as_slice() {
                [] => None,
                [lo, hi] => Some([point(lo, &l.at("limit"))?.to_array(), point(hi, &l.at("limit"))?.to_array()]),
                _ => bail!("{} is two rows of three", l.at("limit")),
            };
            Ok(IkLink { bone: l.need("bone")?, limit })
        };
        Some(Ik {
            target: k.need("target")?,
            iterations: k.whole("iterations")? as u32,
            angle: k.number("angle")?,
            chain: k.items("chain")?.iter().map(link).collect::<Result<_>>()?,
        })
    };
    let local = match (t.maybe_point("local_x")?, t.maybe_point("local_z")?) {
        (Some(x), Some(z)) => Some([x, z]),
        _ => None,
    };
    Ok(Bone {
        name: t.need("name")?,
        head: t.point("head")?,
        tail: t.maybe_point("tail")?,
        parent: t.text("parent")?,
        name_en: t.text("name_en")?,
        tail_bone: t.text("tail_bone")?,
        visible: t.flag("visible")?,
        movable: t.flag("movable")?,
        rotatable: t.flag("rotatable")?,
        deform: t.flag("deform")?,
        layer: t.whole("layer")? as i32,
        after_physics: t.flag("after_physics")?,
        fixed_axis: t.maybe_point("fixed_axis")?,
        local,
        grant,
        ik,
        semantic: t.text("semantic")?,
    })
}

fn mesh(t: &Table) -> Result<Mesh> {
    let uv = t.get("uv");
    let uv = if uv.is_none() {
        None
    } else {
        let a = Array::of(&uv).map_err(|e| anyhow!("{}: {e}", t.at("uv")))?;
        ensure!(a.size() == 0 || (a.rank() == 2 && a.shape()[1] == 2), "{} must be (face corners, 2)", t.at("uv"));
        Some(a.to_floats().chunks_exact(2).map(DVec2::from_slice).collect())
    };
    let normals = t.get("normals");
    let face_mat = t.get("face_mat");
    let pair = |v: &Value, what: &str| -> Result<[u32; 2]> { v.point::<2>(what).map(|p| p.map(|v| v as u32)).map_err(|e| anyhow!("{e}")) };
    let crease = Table::new(&t.get("crease"), t.at("crease"))?;
    let crease: Vec<(Value, Value)> = crease.dict(|d| d.iter().cloned().collect());
    Ok(Mesh {
        name: t.need("name")?,
        verts: points(&t.get("verts"), &t.at("verts"))?,
        faces: faces(&t.get("faces"), &t.at("faces"))?,
        uv,
        face_mat: if face_mat.is_none() { None } else { Some(numbers(&face_mat, &t.at("face_mat"))?.into_iter().map(|v| v as u32).collect()) },
        mats: t.texts("mats")?,
        weights: t.pairs("weights")?.into_iter().map(|(k, v)| Ok((k, numbers(&v, &t.at("weights"))?))).collect::<Result<_>>()?,
        morphs: t.pairs("morphs")?.into_iter().map(|(k, v)| Ok((k, points(&v, &t.at("morphs"))?))).collect::<Result<_>>()?,
        normals: if normals.is_none() { None } else { Some(points(&normals, &t.at("normals"))?) },
        sharp: t.items("sharp")?.iter().map(|v| pair(v, &t.at("sharp"))).collect::<Result<_>>()?,
        subsurf: t.whole("subsurf")? as u32,
        crease: crease.iter().map(|(k, v)| Ok((pair(k, &t.at("crease"))?, v.number().unwrap_or(0.0)))).collect::<Result<_>>()?,
        smooth: t.flag("smooth")?,
    })
}

fn morph(t: &Table) -> Result<Morph> {
    let panel = match t.text("panel")?.as_str() {
        "eye" => Panel::Eye,
        "brow" => Panel::Brow,
        "mouth" => Panel::Mouth,
        "other" => Panel::Other,
        p => bail!("{} panel '{p}' not in ('eye', 'brow', 'mouth', 'other')", t.what),
    };
    Ok(Morph { name: t.need("name")?, panel, name_en: t.text("name_en")? })
}

fn body(t: &Table) -> Result<RigidBody> {
    let size = numbers(&t.get("size"), &t.at("size"))?;
    let size = |i: usize| size.get(i).copied().unwrap_or(0.0);
    let shape = match t.text("shape")?.as_str() {
        "sphere" => Shape::Sphere { radius: size(0) },
        "box" => Shape::Box { half: DVec3::new(size(0), size(1), size(2)) },
        "capsule" => Shape::Capsule { radius: size(0), height: size(1) },
        s => bail!("{} shape '{s}' is none of sphere, box, capsule", t.what),
    };
    let mode = match t.text("mode")?.as_str() {
        "static" => Mode::Static,
        "dynamic" => Mode::Dynamic,
        "dynamic_bone" => Mode::DynamicBone,
        m => bail!("{} mode '{m}' is none of static, dynamic, dynamic_bone", t.what),
    };
    let group = |v: f64| -> Result<u8> {
        ensure!((0.0..16.0).contains(&v), "{}: a group is 0..15, not {v}", t.what);
        Ok(v as u8)
    };
    let mut no_collide = 0;
    for g in numbers(&t.get("no_collide"), &t.at("no_collide"))? {
        no_collide |= 1 << group(g)?;
    }
    Ok(RigidBody {
        name: t.need("name")?,
        bone: t.text("bone")?,
        shape,
        location: t.point("location")?,
        rotation: t.point("rotation")?,
        mode,
        group: group(t.number("group")?)?,
        no_collide,
        mass: t.number("mass")?,
        damping: t.vector("damping")?,
        friction: t.number("friction")?,
        bounce: t.number("bounce")?,
    })
}

fn joint(t: &Table) -> Result<Joint> {
    Ok(Joint {
        name: t.need("name")?,
        a: t.need("a")?,
        b: t.need("b")?,
        location: t.point("location")?,
        rotation: t.point("rotation")?,
        move_lo: t.point("move_lo")?,
        move_hi: t.point("move_hi")?,
        rot_lo: t.point("rot_lo")?,
        rot_hi: t.point("rot_hi")?,
        spring_move: t.point("spring_move")?,
        spring_rot: t.point("spring_rot")?,
    })
}

fn fold(t: &Table) -> Result<Fold> {
    let d = Table::new(&t.get("driver"), t.at("driver"))?;
    let (kind, toward) = match d.text("kind")?.as_str() {
        "angle" => (Measured::Angle, "dir"),
        "twist" => (Measured::Twist, "axis"),
        k => bail!("{} kind '{k}' is none of angle, twist", d.what),
    };
    let piece = t.text("piece")?;
    Ok(Fold {
        morph: t.need("morph")?,
        piece: (!piece.is_empty()).then_some(piece),
        driver: Driver { kind, bone: d.need("bone")?, on: d.need("ref")?, toward: d.point(toward)?, from: d.number("from")?, to: d.number("to")? },
    })
}

fn cloth(t: &Table) -> Result<Cloth> {
    let at = Table::new(&t.get("points"), t.at("points"))?;
    let floats = |k: &str| -> Result<Vec<f32>> { Ok(numbers(&t.get(k), &t.at(k))?.into_iter().map(|v| v as f32).collect()) };
    let rows = |k: &str| numbers(&t.get(k), &t.at(k));
    let settings = match t.get("settings").to_json() {
        serde_json::Value::Object(o) => o,
        _ => Default::default(),
    };
    Ok(Cloth {
        name: t.need("name")?,
        materials: t.texts("materials")?,
        bones: t.texts("bones")?,
        sim: points(&at.get("sim"), &at.at("sim"))?,
        collide: points(&at.get("collide"), &at.at("collide"))?,
        sim_faces: rows("sim_faces")?.as_chunks::<4>().0.iter().map(|f| f.map(|v| v as i32)).collect(),
        pins: floats("pins")?,
        holds: floats("holds")?,
        collides: rows("collides")?.into_iter().map(|v| v as u8).collect(),
        sim_weights: floats("sim_weights")?,
        collide_faces: rows("collide_faces")?.as_chunks::<3>().0.iter().map(|f| f.map(|v| v as i32)).collect(),
        collide_weights: floats("collide_weights")?,
        settings,
    })
}

/// A field of a record.
pub fn field(v: &Value, name: &str) -> Option<Value> {
    match v {
        Value::Record(d) => d.get().named(name).cloned(),
        _ => None,
    }
}

/// The part a shape file's `Part` stands for; its textures and notes are the host's to add.
pub fn part(v: &Value) -> Result<Part> {
    let t = Table::new(v, "part")?;
    let name = t.need("name")?;
    let t = Table { what: name.clone(), ..t };
    let rig = Table::new(&t.get("rig"), t.at("rig"))?;
    Ok(Part {
        name,
        meshes: t.each("meshes", mesh)?,
        materials: t.each("materials", material)?,
        bones: t.each("bones", bone)?,
        morphs: t.each("morphs", morph)?,
        bodies: t.each("bodies", body)?,
        joints: t.each("joints", joint)?,
        frames: t.pairs("frames")?.into_iter().map(|(k, v)| Ok((k, items(&v, &t.at("frames"))?.iter().map(|b| text(b, &t.at("frames"))).collect::<Result<_>>()?))).collect::<Result<_>>()?,
        layers: Layers { folds: rig.each("folds", fold)?, cloth: rig.each("cloth", cloth)? },
        ..Default::default()
    })
}

// ---------------------------------------------------------------------------------------------------- writing
/// A dict of text keys.
pub fn dict(entries: impl IntoIterator<Item = (impl AsRef<str>, Value)>) -> Value {
    let mut d = Dict::default();
    for (k, v) in entries {
        d.set(k.as_ref().into(), v).expect("a text is a key");
    }
    d.into()
}

pub fn list<T>(of: impl IntoIterator<Item = T>, f: impl Fn(T) -> Value) -> Value {
    of.into_iter().map(f).collect::<Vec<_>>().into()
}

/// Gives an entry of [`dict`] a value.
pub fn put(d: &mut Value, key: &str, v: Value) {
    if let Value::Dict(d) = d {
        d.change().set(key.into(), v).expect("a text is a key");
    }
}

pub fn frames(f: &[(String, Vec<String>)]) -> Value {
    dict(f.iter().map(|(k, v)| (k, list(v, |b| b.as_str().into()))))
}

pub fn panel_name(p: Panel) -> &'static str {
    match p {
        Panel::Eye => "eye",
        Panel::Brow => "brow",
        Panel::Mouth => "mouth",
        Panel::Other => "other",
    }
}

fn tuple(v: &[f64]) -> Value {
    Value::tuple(v.iter().map(|&v| v.into()).collect())
}

pub fn rows(v: &[DVec3]) -> Value {
    Array::floats(v.iter().flat_map(|v| v.to_array()).collect(), &[v.len(), 3]).value()
}

fn or_none(v: Option<Value>) -> Value {
    v.unwrap_or(Value::None)
}

fn mesh_value(m: &Mesh) -> Value {
    dict([
        ("name", m.name.as_str().into()),
        ("verts", rows(&m.verts)),
        ("faces", list(m.faces.iter(), |f| list(f, |v| Value::Int(*v as i64)))),
        ("uv", or_none(m.uv.as_ref().map(|uv| Array::floats(uv.iter().flat_map(|t| t.to_array()).collect(), &[uv.len(), 2]).value()))),
        ("face_mat", or_none(m.face_mat.as_ref().map(|f| Array::ints(f.iter().map(|&v| v as i64).collect(), &[f.len()]).value()))),
        ("mats", list(&m.mats, |n| n.as_str().into())),
        ("weights", dict(m.weights.iter().map(|(b, w)| (b, Array::floats(w.clone(), &[w.len()]).value())))),
        ("morphs", dict(m.morphs.iter().map(|(k, d)| (k, rows(d))))),
        ("normals", or_none(m.normals.as_ref().map(|n| rows(n)))),
        ("sharp", list(&m.sharp, |e| Value::tuple(e.iter().map(|v| Value::Int(*v as i64)).collect()))),
        ("subsurf", Value::Int(m.subsurf as i64)),
        ("smooth", m.smooth.into()),
    ])
}

pub fn material_value(m: &Material) -> Value {
    dict([
        ("name", m.name.as_str().into()),
        ("name_en", m.name_en.as_str().into()),
        ("diffuse", tuple(&m.diffuse)),
        ("specular", tuple(&m.specular)),
        ("shininess", m.shininess.into()),
        ("ambient", tuple(&m.ambient)),
        ("texture", m.texture.as_str().into()),
        ("toon", m.toon.as_str().into()),
        ("sphere", m.sphere.as_str().into()),
        ("sphere_mode", match m.sphere_mode { SphereMode::None => "none", SphereMode::Mul => "mul", SphereMode::Add => "add" }.into()),
        ("double_sided", m.double_sided.into()),
        ("drop_shadow", m.drop_shadow.into()),
        ("self_shadow_map", m.self_shadow_map.into()),
        ("self_shadow", m.self_shadow.into()),
        ("alpha_blend", m.alpha_blend.into()),
        ("edge", m.edge.into()),
        ("edge_color", tuple(&m.edge_color)),
        ("edge_size", m.edge_size.into()),
        ("comment", m.comment.as_str().into()),
    ])
}

pub fn bone_value(b: &Bone) -> Value {
    let place = |p: DVec3| tuple(&p.to_array());
    let grant = |g: &Grant| {
        dict([("parent", g.parent.as_str().into()), ("rotate", g.rotate.into()), ("move", g.translate.into()), ("ratio", g.ratio.into())])
    };
    let ik = |k: &Ik| {
        let limit = |l: [[f64; 3]; 2]| list(l, |r| list(r, |v| v.into()));
        let link = |l: &IkLink| dict([("bone", l.bone.as_str().into()), ("limit", or_none(l.limit.map(limit)))]);
        dict([
            ("target", k.target.as_str().into()),
            ("iterations", Value::Int(k.iterations as i64)),
            ("angle", k.angle.into()),
            ("chain", list(&k.chain, link)),
        ])
    };
    dict([
        ("name", b.name.as_str().into()),
        ("head", place(b.head)),
        ("tail", or_none(b.tail.map(place))),
        ("parent", b.parent.as_str().into()),
        ("name_en", b.name_en.as_str().into()),
        ("tail_bone", b.tail_bone.as_str().into()),
        ("visible", b.visible.into()),
        ("movable", b.movable.into()),
        ("rotatable", b.rotatable.into()),
        ("deform", b.deform.into()),
        ("layer", Value::Int(b.layer as i64)),
        ("after_physics", b.after_physics.into()),
        ("fixed_axis", or_none(b.fixed_axis.map(place))),
        ("local_x", or_none(b.local.map(|l| place(l[0])))),
        ("local_z", or_none(b.local.map(|l| place(l[1])))),
        ("grant", or_none(b.grant.as_ref().map(grant))),
        ("ik", or_none(b.ik.as_ref().map(ik))),
        ("semantic", b.semantic.as_str().into()),
    ])
}

fn body_value(b: &RigidBody) -> Value {
    let (shape, size) = match b.shape {
        Shape::Sphere { radius } => ("sphere", [radius, 0.0, 0.0]),
        Shape::Box { half } => ("box", half.to_array()),
        Shape::Capsule { radius, height } => ("capsule", [radius, height, 0.0]),
    };
    let mode = match b.mode {
        Mode::Static => "static",
        Mode::Dynamic => "dynamic",
        Mode::DynamicBone => "dynamic_bone",
    };
    dict([
        ("name", b.name.as_str().into()),
        ("bone", b.bone.as_str().into()),
        ("shape", shape.into()),
        ("size", tuple(&size)),
        ("location", tuple(&b.location.to_array())),
        ("rotation", tuple(&b.rotation.to_array())),
        ("mode", mode.into()),
        ("group", Value::Int(b.group as i64)),
        ("no_collide", Value::tuple((0..16).filter(|g| b.no_collide >> g & 1 == 1).map(Value::Int).collect())),
        ("mass", b.mass.into()),
        ("damping", tuple(&b.damping)),
        ("friction", b.friction.into()),
        ("bounce", b.bounce.into()),
    ])
}

fn joint_value(j: &Joint) -> Value {
    let place = |p: DVec3| tuple(&p.to_array());
    dict([
        ("name", j.name.as_str().into()),
        ("a", j.a.as_str().into()),
        ("b", j.b.as_str().into()),
        ("location", place(j.location)),
        ("rotation", place(j.rotation)),
        ("move_lo", place(j.move_lo)),
        ("move_hi", place(j.move_hi)),
        ("rot_lo", place(j.rot_lo)),
        ("rot_hi", place(j.rot_hi)),
        ("spring_move", place(j.spring_move)),
        ("spring_rot", place(j.spring_rot)),
    ])
}

/// What a `Part` of the shape files is made from: the fields of one that was kept.
pub fn made(p: &Part, info: Value) -> Value {
    dict([
        ("meshes", list(&p.meshes, mesh_value)),
        ("materials", list(&p.materials, material_value)),
        ("bones", list(&p.bones, bone_value)),
        ("bodies", list(&p.bodies, body_value)),
        ("joints", list(&p.joints, joint_value)),
        ("morphs", list(&p.morphs, |m| {
            dict([("name", m.name.as_str().into()), ("panel", panel_name(m.panel).into()), ("name_en", m.name_en.as_str().into())])
        })),
        ("frames", frames(&p.frames)),
        ("info", info),
    ])
}

/// A value of the spec as a shape file reads it.
pub fn toml(v: &toml::Value) -> Value {
    match v {
        toml::Value::String(s) => s.as_str().into(),
        toml::Value::Integer(n) => Value::Int(*n),
        toml::Value::Float(v) => (*v).into(),
        toml::Value::Boolean(b) => (*b).into(),
        toml::Value::Datetime(d) => d.to_string().into(),
        toml::Value::Array(a) => list(a, toml),
        toml::Value::Table(t) => dict(t.iter().map(|(k, v)| (k, toml(v)))),
    }
}
