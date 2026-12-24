//! A prop worn by a standing character (docs/design.md: Prop card `use.wear`, Building: props): it rides a bone at the
//! place its card says, with a strap fitted to her body and its cable hung from the jack to the floor. The maths is
//! [`mk_build::wear`] and [`mk_build::cable`]; this reads the scene and writes to it.
//!
//! The pose stage calls [`apply`] for every member before the arms are solved, so hands can grip the worn prop, and
//! [`fit_cables`] once the base pose stands. The strap is laid over her own surface as she stands at rest; what holds each
//! of its points is kept on the prop ([`Worn::strap`]) for the sim stage, which makes the band move.

use crate::ctx::{Ctx, Report};
use crate::mesh::scene_mesh;
use crate::prop::{Prop, StrapBand, Worn, vec3};
use crate::rig::{BoneMap, attach_to_bone, bone, model_meshes, resolve_bone, rest};
use crate::{Member, Table};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec3};
use mk_base::np::{py_round, rint};
use mk_base::pyjson::{Repr, sorted};
use mk_base::xf::{Matrix4, Vector3};
use mk_build::moves::body::Skinned;
use mk_build::wear::{self as wr, On, Strap, strap};
use mk_base::families;
use mk_build::cable;
use mk_scene::{IdRef, Material, MeshData, ObjectId, Scene, Val};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;

fn number(t: &Table, key: &str, default: f64) -> Result<f64> {
    t.get(key).map_or(Ok(default), |v| v.as_f64().ok_or_else(|| anyhow!("{key} = {}: expected a number", v.repr())))
}

/// Every bone under `top`, itself too.
fn below<'a>(sc: &'a Scene, arm: ObjectId, top: &'a str, off: &mut HashSet<&'a str>) -> Result<()> {
    off.insert(top);
    // a parent comes before its children
    for b in &sc[sc.armature_of(arm)?].bones {
        if b.parent.as_deref().is_some_and(|p| off.contains(p)) {
            off.insert(&b.name);
        }
    }
    Ok(())
}

/// Her strap: what is laid (the armature's rest frame), and what carries each point.
fn lay(ctx: &mut Ctx, m: &Wearer, prop: &str, card: &Table, sp: &Table, at: &DMat4, ride: &str) -> Result<(Vec<wr::StrapPoint>, strap::Carried, Width)> {
    let turn = DMat3::from_mat4(*at);
    let mut ends = [(DVec3::ZERO, DVec3::Z); 2];
    for (end, key) in ends.iter_mut().zip(["top", "bottom"]) {
        let name = sp.get(key).unwrap_or(&Value::Null);
        let found = name.as_str().map(|n| strap::anchor(card, n)).transpose()?.flatten();
        let (p, d) = found.ok_or_else(|| {
            anyhow!("prop {}: wear strap {key} = {} is not one of its anchors ({})", prop.repr(), name.repr(), anchors(card))
        })?;
        *end = (at.transform_point3(p), turn * d);
    }
    let over = sp.get("over").and_then(Value::as_str).unwrap_or("arm.L").replace("shoulder.", "arm.");
    let joint = m.bones.get(&over).ok_or_else(|| {
        anyhow!("prop {}: the strap goes over {}, which the model lacks", prop.repr(), over.repr())
    })?;
    let head = |sc: &Scene, b: &str| bone(sc, m.arm, b).map(|b| DVec3::from_array(b.head_local));
    let shoulder = head(&ctx.sc, joint)?;
    let spine = ["lower_body", "upper_body", "upper_body2", "neck"].iter().filter_map(|s| m.bones.get(s));
    let spine = wr::spine_axis(&spine.map(|b| head(&ctx.sc, b)).collect::<Result<Vec<_>>>()?);
    let rig = m.rig.as_deref().and_then(Value::as_object);
    let radius = strap::torso_radius(rig, m.bones.get("upper_body2").or(m.bones.get("upper_body")));
    let w = Width {
        width: number(sp, "width", 0.05)?,
        thick: number(sp, "thickness", 0.004)?,
        standoff: number(sp, "standoff", 0.007)?,
    };

    // her trunk and clothes, without what hangs or swings, her arms and her head
    let meshes = model_meshes(&mut ctx.sc, m.arm);
    let back = DMat4::from(ctx.sc.world(m.arm)?.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?);
    let read: Vec<(Arc<MeshData>, DMat4)> =
        meshes.iter().map(|&o| Ok((ctx.sc.geometry(o)?, back * DMat4::from(ctx.sc.world(o)?)))).collect::<Result<_>>()?;
    let sc = &ctx.sc;
    let names: HashSet<&str> = sc[sc.armature_of(m.arm)?].bones.iter().map(|b| b.name.as_str()).collect();
    let mut off: HashSet<&str> = HashSet::new();
    for sem in ["arm.L", "arm.R", "head"] {
        if let Some(b) = m.bones.get(sem) {
            below(sc, m.arm, b, &mut off)?;
        }
    }
    let chains = rig.and_then(|r| r.get("chains")?.as_array());
    off.extend(chains.into_iter().flatten().filter_map(|c| c["bones"].as_array()).flatten().filter_map(Value::as_str));
    let skinned: Vec<Skinned> = read
        .iter()
        .map(|(g, world)| Skinned {
            at: &g.positions,
            corners: &g.corner_verts,
            faces: &g.face_offsets,
            groups: &g.vertex_groups,
            deform: &g.deform_offsets,
            deform_groups: &g.deform_groups,
            deform_weights: &g.deform_weights,
            world: *world,
        })
        .collect();
    let is_bone = |b: &str| names.contains(b);
    let trunk = strap::Trunk::new(&skinned, &is_bone, &off)?
        .ok_or_else(|| anyhow!("{}: no surface to lay a strap on (no mesh faces on her trunk)", sc[m.arm].name))?;
    let how = Strap {
        top: ends[0],
        bottom: ends[1],
        shoulder,
        left: !shoulder.x.is_sign_negative(),
        radius,
        standoff: w.standoff,
        width: w.width,
        n: 96,
    };
    let path = wr::strap_path(&how, &spine, |p, d, far| trunk.hit(p, d, far).map(|h| (h.0, h.1)));
    let carried = strap::carry(&path, &trunk, ride, w.width);
    Ok((path, carried, w))
}

#[derive(Clone, Copy)]
struct Width {
    width: f64,
    thick: f64,
    standoff: f64,
}

/// What `apply` needs of a member while the context is written to.
struct Wearer {
    arm: ObjectId,
    bones: Arc<BoneMap>,
    rig: Option<Arc<Value>>,
}

impl From<&Member> for Wearer {
    fn from(m: &Member) -> Self {
        Wearer { arm: m.arm, bones: m.bones.clone(), rig: m.rig.clone() }
    }
}

/// The names of a card's anchors, as an error lists them.
fn anchors(card: &Table) -> String {
    let all = card.get("use").and_then(|u| u.get("anchor")?.as_array());
    sorted(all.into_iter().flatten().filter_map(|a| a["name"].as_str()))
}

fn build_strap(ctx: &mut Ctx, m: &Wearer, prop: &mut Prop, sp: &Table, at: &DMat4, ride: &str) -> Result<(Value, StrapBand)> {
    let (path, carried, w) = lay(ctx, m, &prop.name, &prop.card, sp, at, ride)?;
    // the armature's frame -> the prop's (its axes are orthonormal)
    let (back, o) = (DMat3::from_mat4(*at).transpose(), at.w_axis.truncate());
    let own: Vec<DVec3> = path.iter().map(|p| back * (p.at - o)).collect();
    let faces: Vec<DVec3> = path.iter().map(|p| back * p.normal).collect();
    let (mesh, roles) = scene_mesh(&strap::band_mesh(&own, &faces, w.width, w.thick))?;
    let named = sp.get("material").unwrap_or(&Value::Null);
    let material = named.as_str().and_then(|n| ctx.sc.find::<Material>(n));
    if material.is_none() {
        let line = format!("prop {}: strap material {} does not exist: the strap has none", prop.name.repr(), named.repr());
        ctx.warn(line);
    }
    let name = format!("{}_strap", prop.name);
    let props = ctx.sc.make_collection("Props", None)?;
    let slots = vec![material; if material.is_some() { roles.len() } else { 0 }];
    let object = ctx.sc.make_mesh(&name, mesh, &slots, [0.0; 3], [0.0; 3], Some(props), Some(prop.root))?;

    // capsules along the band go with the prop's colliders (the strand sim's and the checks'), for the hair alone: clothes
    // are under a strap
    let mut hair = families::HAIR_FAMILIES;
    hair.sort_unstable();
    let caps: Vec<Value> = strap::colliders(&path, w.width, w.thick)
        .into_iter()
        .map(|(a, b)| {
            let place = |p: DVec3| (back * (p - o)).to_array();
            json!({"type": "capsule", "object": name, "a": place(a), "b": place(b), "R": 0.5 * w.width,
                   "tag": format!("{}:strap", prop.name), "families": hair})
        })
        .collect();
    let count = caps.len();
    let mut all = prop.colliders().to_vec();
    all.extend(caps);
    prop.card.insert("colliders".to_owned(), all.into());

    let length: f64 = path.windows(2).map(|p| p[1].at.distance(p[0].at)).sum();
    let of = |on: On| carried.on.iter().filter(|x| **x == on).count();
    let rig = m.rig.as_deref().and_then(Value::as_object);
    let radius = strap::torso_radius(rig, m.bones.get("upper_body2").or(m.bones.get("upper_body")));
    let report = json!({"object": name, "points": path.len(), "length_m": py_round(length, 3), "radius_m": py_round(radius, 4),
                        "colliders": count, "carried": of(On::Her), "free": of(On::Air)});
    let band = StrapBand {
        object,
        path: path.iter().map(|p| p.at).collect(),
        normals: path.iter().map(|p| p.normal).collect(),
        on: carried.on,
        under: carried.under,
        bones: carried.bones,
        weights: carried.weights,
        width: w.width,
        thick: w.thick,
        standoff: w.standoff,
        slack: number(sp, "slack", strap::STRAP_SLACK)?,
        sim: sp.get("sim").is_none_or(|s| s.as_bool().unwrap_or(true)),
    };
    Ok((report, band))
}

/// Wear every prop whose `wear` names the member `cast`: hung on its bone at the card's place, its strap built. A project's
/// `cable = false` (unplugged) hides the cord and the plug from the render. The report is by prop.
pub fn apply(ctx: &mut Ctx, cast: &str) -> Result<Report> {
    let mut out = Report::new();
    let m = Wearer::from(ctx.cast.get(cast).ok_or_else(|| anyhow!("no cast member {}", cast.repr()))?);
    let specs: Vec<(String, strap::Worn)> = ctx
        .entries("prop")
        .filter_map(|s| Some(strap::worn(s).transpose()?.map(|w| (s.get("name").and_then(Value::as_str).unwrap_or("").to_owned(), w))))
        .collect::<Result<_>>()?;
    for (name, w) in specs.into_iter().filter(|(_, w)| w.cast == cast) {
        let mut prop = ctx.props.get(&name).cloned().ok_or_else(|| anyhow!("prop {}: no such prop", name.repr()))?;
        let card_use = prop.card.get("use").and_then(Value::as_object).cloned();
        let read = |sc: &Scene| -> Result<_> {
            let e = wr::entry(card_use.as_ref(), w.entry.as_deref())?;
            let on = resolve_bone(sc, m.arm, &m.bones, wr::bone(e, Some(&w.own))?)?;
            let measure = m.rig.as_deref().and_then(|r| r.get("measure")?.as_object()).filter(|t| !t.is_empty());
            let measure = measure.ok_or_else(|| {
                anyhow!("the model has no measurements: wear needs the rig.json of cast {} (`measure`)", cast.repr())
            })?;
            let at = wr::matrix(e, measure, DVec3::from_array(bone(sc, m.arm, &on)?.head_local), Some(&w.own))?;
            let table = |key| wr::table(e, Some(&w.own), key);
            Ok((e.clone(), on, at, table("strap")?, table("cable")?))
        };
        let (entry, on, at, strap, cable) = read(&ctx.sc).map_err(|e| anyhow!("prop {}: wear: {e}", name.repr()))?;
        let inv = mk_base::exact::inv4(&rest(&ctx.sc, m.arm, &on)?.to_f64())?;
        let rel = mk_base::exact::mm(&inv, &at.transpose().to_cols_array_2d());
        attach_to_bone(&mut ctx.sc, prop.root, m.arm, &on, &Matrix4::from(rel))?;
        ctx.sc.update()?;
        let place = at.w_axis.truncate().to_array().map(|v| rint(v * 1e3) as i64);
        let mut rep = json!({"bone": on, "entry": entry.get("name"), "at_mm": place});
        let mut worn = Worn { cast: cast.to_owned(), entry: Some(entry), over: Some(w.own), at, cable, strap: None, floor_z: None };
        if let Some(sp) = strap {
            let (r, band) = build_strap(ctx, &m, &mut prop, &sp, &at, &on)?;
            rep["strap"] = r;
            worn.strap = Some(band);
        }
        if worn.over.as_ref().and_then(|o| o.get("cable")) == Some(&Value::Bool(false)) {
            let own = worn.entry.as_ref().and_then(|e| e.get("cable")?.get("object")?.as_str()).map(str::to_owned);
            for o in [own.unwrap_or_else(|| format!("{name}_cable")), format!("{name}_plug")] {
                if let Some(ob) = ctx.sc.find(&o) {
                    ctx.sc.edit::<mk_scene::Object>(ob).hide_render = true;
                }
            }
        }
        prop.worn = Some(worn);
        ctx.props.insert(name.clone(), prop);
        ctx.log(format_args!("wear {name} {cast} {on}"));
        out.insert(name, rep);
    }
    Ok(out)
}

/// Hang the cable of every worn prop again, from its jack to the floor under its wearer, at the settled base pose. The
/// lower end stays where it lies; the top follows the jack.
pub fn fit_cables(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let keep = ctx.sc.frame_current();
    let hung: Vec<(String, Table, String)> = ctx
        .props
        .iter()
        .filter_map(|(n, p)| p.worn.as_ref().and_then(|w| Some((n.to_owned(), w.cable.clone()?, w.cast.clone()))))
        .filter(|h| !h.1.is_empty())
        .collect();
    // every cable is read on the settled frame, taken once: a cable's own writes move nothing another one reads
    if !hung.is_empty() {
        ctx.sc.goto(ctx.settled() as i32)?;
    }
    for (name, cs, cast) in hung {
        let (root, card) = ctx.props.get(&name).map(|p| (p.root, &p.card)).expect("a prop just listed");
        let (arm, floor) = ctx.cast.get(&cast).map(|m| (m.arm, m.root)).ok_or_else(|| anyhow!("no cast member {}", cast.repr()))?;
        let want = cs.get("anchor").and_then(Value::as_str).unwrap_or("jack");
        let all = card.get("use").and_then(|u| u.get("anchor")?.as_array());
        let anchor = all.into_iter().flatten().rfind(|a| a["name"] == want).cloned();
        let cord = cs.get("object").and_then(Value::as_str).map_or_else(|| format!("{name}_cable"), str::to_owned);
        let sc = &mut ctx.sc;
        let jack = anchor.as_ref().and_then(|a| a["object"].as_str()).filter(|o| !o.is_empty()).and_then(|o| sc.find(o));
        let (Some(anchor), Some(jack), Some(ob)) = (anchor, jack, sc.find::<mk_scene::Object>(&cord)) else {
            bail!(
                "prop {}: wear cable needs an anchor with an `object` and the cable object ({}); the card's anchors: {}",
                name.repr(),
                cs.get("object").map_or("None".to_owned(), Repr::repr),
                anchors(card)
            );
        };
        let jack: ObjectId = jack;
        let hold = sc.world(jack)?;
        let top: Vector3 = hold.translation();
        let way = anchor.get("dir").map_or(Ok(Vector3::new(0.0, 0.0, -1.0)), vec3)?;
        let way = (sc.world(root)?.to_3x3() * way).normalized();
        let floor_z = f64::from(sc.world(floor)?.translation()[2]);
        let turn: DMat3 = sc.world(arm)?.to_3x3().into();
        let mut h = cable::Hang::new(top.into(), way.into(), floor_z);
        h.tail = match cs.get("trail").filter(|t| !t.is_null()) {
            None => strap::trail(&turn).to_array(),
            Some(t) => match t.as_array().map(Vec::as_slice) {
                Some([x, y]) if x.is_number() && y.is_number() => [x.as_f64().unwrap_or(0.0), y.as_f64().unwrap_or(0.0)],
                _ => bail!("prop {}: wear cable: trail = {}: expected [x, y]", name.repr(), t.repr()),
            },
        };
        h.radius = number(&cs, "radius", 0.0032)?;
        h.out = number(&cs, "out", h.out)?;
        h.sway = number(&cs, "sway", h.sway)?;
        h.reach = number(&cs, "reach", h.reach)?;
        h.tail_len = number(&cs, "tail_len", h.tail_len)?;
        h.slack = number(&cs, "slack", h.slack)?;
        let follow = number(&cs, "follow", 0.35)?;
        let pts = cable::hang(&h).map_err(|e| anyhow!("prop {}: wear cable: {e}", name.repr()))?;

        let Some(mk_scene::Data::Curve(curve)) = sc.data(ob) else { bail!("prop {}: wear cable: {cord} is no curve", name.repr()) };
        let line: Vec<[f64; 4]> = pts.iter().map(|p| p.extend(1.0).to_array()).collect();
        sc.set_splines(curve, &[("NURBS", &line)])?;
        let c = sc.edit(curve);
        c.splines[0].props.0.set("order_u", 4);
        c.splines[0].props.0.set("use_endpoint_u", true);
        c.props.0.set("bevel_depth", f64::from(h.radius as f32));
        let hooks: Vec<String> = sc[ob].modifiers.iter().filter(|m| m.kind == "HOOK").map(|m| m.name.clone()).collect();
        for m in hooks {
            sc.remove_modifier(ob, &m)?;
        }
        sc.set_parent(ob, None)?;
        sc.place(ob, &Matrix4::IDENTITY, None)?;
        sc.update()?;
        let hook = Val::Id(Arc::new(IdRef { id_type: "OBJECT".to_owned(), name: sc[jack].name.clone(), library: None }));
        let back = sc.world(jack)?.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?;
        sc.add_modifier(ob, "hook_jack", "HOOK", |m| {
            let list = |v: &[f32]| Val::List(v.iter().map(|&x| Val::Num(x.into())).collect());
            m.props.0.insert("object", hook);
            m.props.0.insert("center", list(&top.0));
            m.props.0.set("falloff_type", "SMOOTH");
            m.props.0.set("falloff_radius", f64::from(follow as f32));
            m.props.0.set("use_falloff_uniform", true);
            m.props.0.insert("matrix_inverse", list(back.0.as_flattened()));
        })?;
        let length = py_round(cable::length(&pts), 2);
        let rep = json!({"points": pts.len(), "top": top.to_f64().map(|v| py_round(v, 3)), "floor_z": py_round(floor_z, 3),
                         "length_m": length, "follow_m": f64::from(follow as f32)});
        // the sim's floor: the wearer's root may be keyed off it later
        if let Some(w) = ctx.props.get_mut(&name).and_then(|p| p.worn.as_mut()) {
            w.floor_z = Some(floor_z);
        }
        ctx.log(format_args!("cable {name} {} m", mk_base::pyjson::float(length)));
        out.insert(name, rep);
    }
    ctx.sc.goto(keep)?;
    Ok(out)
}
