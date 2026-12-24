//! A model's morphs bound to one row of sliders: every morph is a shape key of an empty mesh (`.placeholder`) under the
//! model's root, whose drivers sum each morph, and the group morphs that hold it, into the mesh's shape keys, the bones'
//! constraints, the materials' groups and the UV maps' warps.
//!
//! The add-on names what it binds by an address of its run (`mmd_bind<number>`); here it is `mmd_bind.<i>`, in order.

use std::collections::HashSet;

use glam::DVec3;
use mkr_rig::scene::{
    AnimData, Driver, DriverTarget, DriverVar, FCurve, IdRef, KeyBlock, Modifier, Owner, Props, ShapeKeys, Val,
};

use super::armature::{self, Con, PoseRecord, Rig};
use super::material::Bind;
use super::mesh::{SCALE, turn};
use super::template;
use crate::pmx::{Model, Offsets};

pub const SLIDERS: &str = ".placeholder";
pub const DUMMY: &str = ".dummy_armature";
const FIRST: &str = "--- morph sliders ---";
const BASE: &str = "mmd_bind_ctrl_base";

/// A UV morph as the mesh carries it: the groups that weigh it and what its slider is multiplied by.
pub struct UvMorph {
    morph: usize,
    scale: f32,
    /// (group name, UV map, along V, the warp's other way round), those of a map that is there.
    warps: Vec<(String, String, bool, bool)>,
    pub groups: Vec<(String, Vec<(u32, f32)>)>,
}

impl UvMorph {
    /// Whether it bends a UV map the mesh has (the mesh is then drawn anew each frame).
    pub fn warped(&self) -> bool {
        !self.warps.is_empty()
    }
}

/// The morphs' names: the file's, unique among all of them.
pub fn names(model: &Model) -> Vec<String> {
    let mut taken = HashSet::new();
    model.morphs.iter().map(|m| armature::unique(if m.name.is_empty() { "Morph" } else { &m.name }, &mut taken)).collect()
}

/// How many morphs are more than shape keys: any, and the model is bound.
pub fn beyond_shapes(model: &Model) -> usize {
    use Offsets::*;
    model.morphs.iter().filter(|m| matches!(m.offsets, Group(_) | Bone(_) | Material(_) | Uv(..))).count()
}

pub fn uv_morphs(model: &Model, names: &[String]) -> Vec<UvMorph> {
    let mut out = Vec::new();
    for (i, m) in model.morphs.iter().enumerate() {
        let Offsets::Uv(channel, rows) = &m.offsets else { continue };
        let most = rows.iter().flat_map(|r| r.1).fold(0.0f32, |a, x| a.max(x.abs()));
        let scale = most.max(1.0);
        let mut groups: Vec<(String, Vec<(u32, f32)>)> = Vec::new();
        let mut warps = Vec::new();
        for (v, d) in rows {
            for (axis, x) in ["X", "Y", "Z", "W"].iter().zip(d) {
                if *x == 0.0 {
                    continue;
                }
                let vertical = matches!(*axis, "Y" | "W");
                // V runs the other way in Blender
                let minus = (*x < 0.0) != vertical;
                let name = format!("UV_{}{}{axis}", names[i], if minus { '-' } else { '+' });
                let k = groups.iter().position(|g| g.0 == name).unwrap_or_else(|| {
                    let second = matches!(*axis, "Z" | "W");
                    let map = match (*channel, second) {
                        (0, false) => Some("UVMap".to_string()),
                        (0, true) => None,
                        (c, false) => Some(format!("UV{c}")),
                        (c, true) => Some(format!("_UV{c}")),
                    };
                    if let Some(map) = map.filter(|_| *channel as usize <= model.add_uv_count) {
                        warps.push((name.clone(), map, vertical, minus));
                    }
                    groups.push((name, Vec::new()));
                    groups.len() - 1
                });
                let w = x.abs() / scale;
                match groups[k].1.iter_mut().find(|r| r.0 == *v) {
                    Some(r) => r.1 = (r.1 + w).min(1.0),
                    None => groups[k].1.push((*v, w)),
                }
            }
        }
        out.push(UvMorph { morph: i, scale, warps, groups });
    }
    out
}

/// What binding adds to a model.
pub struct Bound {
    pub sliders: ShapeKeys,
    pub dummy: Rig,
    /// The dummy pose bones' places and turns `(w, x, y, z)`, in its bones' order.
    pub dummy_pose: Vec<([f64; 3], [f64; 4])>,
    /// By pose bone of the model: the constraints of its bone morphs.
    pub cons: Vec<(usize, Con)>,
    pub modifiers: Vec<Modifier>,
    pub anim: Vec<AnimData>,
    pub fcurves: Vec<FCurve>,
}

pub fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\""))
}

/// The variables that make a morph's value: its slider (`letter`), a UV morph's scale, and each group morph's slider with
/// its share.
struct Sum<'a> {
    model: &'a Model,
    names: &'a [String],
    root: &'a str,
}

impl Sum<'_> {
    fn of(&self, morph: usize, letter: char, scale: Option<f32>) -> (String, Vec<DriverVar>) {
        let mut vars: Vec<DriverVar> = Vec::new();
        let slider = |m: usize| format!("data.shape_keys.key_blocks[{}].value", quoted(&self.names[m]));
        let mut add = |letter: char, object: &str, path: String, value: f64| {
            let name = format!("{letter}{}", vars.len() + 1);
            let target = DriverTarget {
                id: Some(IdRef { id_type: "OBJECT".into(), name: object.into(), library: None }),
                data_path: path,
                value: Some(Val::Num(value)),
                ..template::get().driver_target.clone()
            };
            vars.push(DriverVar { name: name.clone(), kind: "SINGLE_PROP".into(), targets: vec![target] });
            name
        };
        let mut sum = add(letter, SLIDERS, slider(morph), 0.0);
        let times = scale.map(|s| {
            let path = format!("mmd_root.uv_morphs[{}].vertex_group_scale", quoted(&self.names[morph]));
            add('s', self.root, path, s as f64)
        });
        for (g, m) in self.model.morphs.iter().enumerate() {
            let Offsets::Group(entries) = &m.offsets else { continue };
            for (_, share) in entries.iter().filter(|e| e.0 as usize == morph) {
                let a = add('g', SLIDERS, slider(g), 0.0);
                let path = format!(
                    "mmd_root.group_morphs[{}].data[{}].factor",
                    quoted(&self.names[g]),
                    quoted(&self.names[morph])
                );
                let b = add('w', self.root, path, *share as f64);
                sum += &format!("+{a}*{b}");
            }
        }
        match times {
            Some(s) => (format!("({sum})*{s}"), vars),
            None => (sum, vars),
        }
    }
}

fn anim(collection: &str, name: &str, embedded: Option<&str>) -> AnimData {
    AnimData {
        owner: Owner { collection: collection.into(), name: name.into(), embedded: embedded.map(Into::into) },
        action: None,
        action_blend_type: "REPLACE".into(),
        action_extrapolation: "HOLD".into(),
        action_influence: 1.0,
        use_nla: true,
        use_tweak_mode: false,
        nla_tracks: Vec::new(),
        drivers: Vec::new(),
    }
}

fn block(name: &str, reference: &str, i: usize, wide: bool) -> KeyBlock {
    KeyBlock {
        name: name.into(),
        value: 0.0,
        slider_min: if wide { -10.0 } else { 0.0 },
        slider_max: if wide { 10.0 } else { 1.0 },
        relative_key: Some(reference.into()),
        mute: false,
        interpolation: "KEY_LINEAR".into(),
        vertex_group: String::new(),
        // a tenth after the one before, summed in 32 bits, a hundred times
        frame: ((0..i).fold(0.0f32, |t, _| t + 0.1) * 100.0) as f64,
    }
}

fn keys(name: &str, mesh: &str, blocks: Vec<KeyBlock>) -> ShapeKeys {
    ShapeKeys {
        name: name.into(),
        user: Some(IdRef { id_type: "MESH".into(), name: mesh.into(), library: None }),
        use_relative: true,
        reference_key: blocks.first().map(|b| b.name.clone()),
        eval_time: 0.0,
        blocks,
        custom: Props::default(),
        custom_ranges: Default::default(),
        custom_defaults: Props::default(),
    }
}

/// The mesh's shape keys; a bound morph's slider goes from -10 to 10.
pub fn shape_keys(mesh: &mk_scene::MeshData, stem: &str, bound: bool) -> ShapeKeys {
    let blocks = mesh
        .shape_keys
        .iter()
        .enumerate()
        .map(|(i, (n, _))| block(n, "Basis", i, bound && i > 0 && !n.starts_with("mmd_sdef_")))
        .collect();
    keys("Key", stem, blocks)
}

/// The names one member's datablocks have.
pub struct Names<'a> {
    pub root: &'a str,
    pub arm: &'a str,
}

pub fn bind(
    model: &Model,
    morphs: &[String],
    who: Names,
    rig: &Rig,
    uv: &[UvMorph],
    materials: &[String],
    material_binds: &[Bind],
) -> Bound {
    let sum = Sum { model, names: morphs, root: who.root };
    let mut fcurves: Vec<FCurve> = Vec::new();
    let mut drive = |owner: &mut AnimData, path: String, expression: String, variables: Vec<DriverVar>| {
        let mut fc = template::get().driver_curve.clone();
        fc.data_path = path;
        fcurves.push(fc);
        owner.drivers.push(Driver {
            fcurve: fcurves.len() - 1,
            kind: "SCRIPTED".into(),
            expression,
            use_self: false,
            is_valid: true,
            is_simple_expression: Some(true),
            variables,
        });
    };

    // the sliders: group morphs, shape keys, bones, UVs, materials
    let mut order: Vec<usize> = Vec::with_capacity(morphs.len());
    let kinds: [fn(&Offsets) -> bool; 5] = [
        |o| matches!(o, Offsets::Group(_)),
        |o| matches!(o, Offsets::Vertex(_)),
        |o| matches!(o, Offsets::Bone(_)),
        |o| matches!(o, Offsets::Uv(..)),
        |o| matches!(o, Offsets::Material(_)),
    ];
    for kind in kinds {
        order.extend(model.morphs.iter().enumerate().filter(|(_, m)| kind(&m.offsets)).map(|(i, _)| i));
    }
    let mut blocks = vec![block(FIRST, FIRST, 0, false)];
    blocks.extend(order.iter().enumerate().map(|(k, &i)| block(&morphs[i], FIRST, k + 1, false)));
    let sliders = keys("Key.001", SLIDERS, blocks);

    // the dummy armature: a bone a bone morph's entry, then the base and a bone a UV morph
    let mut dummy = Rig {
        bones: Vec::new(),
        pose: Vec::new(),
        collections: Vec::new(),
        names: Vec::new(),
        axes: Vec::new(),
    };
    let mut dummy_pose = Vec::new();
    let mut place = |dummy: &mut Rig, name: &str, parent: Option<&str>, at: [f64; 3], q: [f64; 4]| {
        dummy.bones.push(armature::upright(name, parent));
        dummy.pose.push(PoseRecord { ik_limit: None, constraints: Vec::new(), mmd: armature::plain_mmd_bone(true) });
        dummy_pose.push((at, q));
    };
    let mut uv_anim = anim("objects", DUMMY, None);
    let mut count = 0;
    let mut cons = Vec::new();
    let mut bone_drives = Vec::new();
    for (i, m) in model.morphs.iter().enumerate() {
        let Offsets::Bone(entries) = &m.offsets else { continue };
        for (bone, shift, q) in entries {
            let Some(name) = usize::try_from(*bone).ok().and_then(|b| rig.names.get(b)) else { continue };
            let Some(at) = rig.bones.iter().position(|b| b.name == *name) else { continue };
            let axes = rig.axes[*bone as usize].transpose();
            let v = |p: [f32; 3]| DVec3::from_array(turn(p).map(f64::from));
            let t = axes * v(*shift) * SCALE as f64;
            let r = axes * -v([q[0], q[1], q[2]]);
            let own = format!("mmd_bind.{count:03}");
            count += 1;
            place(&mut dummy, &own, None, t.to_array(), [q[3] as f64, r.x, r.y, r.z]);
            for (end, template) in [("ROT", "bind_ROT"), ("LOC", "bind_LOC")] {
                cons.push((
                    at,
                    Con { template, name: format!("{own}.{end}"), subtarget: own.clone(), dummy: true, set: Vec::new() },
                ));
            }
            bone_drives.push((name.clone(), own, i));
        }
    }
    let shadows: Vec<String> = dummy.bones.iter().map(|b| b.name.clone()).collect();
    const STILL: ([f64; 3], [f64; 4]) = ([0.0; 3], [1.0, 0.0, 0.0, 0.0]);
    place(&mut dummy, BASE, None, STILL.0, STILL.1);
    let mut modifiers = Vec::new();
    let mut warps = 0;
    for m in uv {
        let own = format!("mmd_bind.{count:03}");
        count += 1;
        place(&mut dummy, &own, Some(BASE), STILL.0, STILL.1);
        let (expression, variables) = sum.of(m.morph, 'u', Some(m.scale));
        drive(&mut uv_anim, format!("pose.bones[{}].location", quoted(&own)), expression, variables);
        for (group, map, vertical, minus) in &m.warps {
            let mut w = template::get().modifiers["UV_WARP"].clone();
            w.name = format!("mmd_bind.uv{warps:03}");
            warps += 1;
            let (from, to) = if *minus { (BASE, &*own) } else { (&*own, BASE) };
            let axes = if *vertical { ("Y", "X") } else { ("X", "Y") };
            for (k, v) in [
                ("name", &*w.name),
                ("vertex_group", group),
                ("uv_layer", map),
                ("bone_from", from),
                ("bone_to", to),
                ("axis_u", axes.0),
                ("axis_v", axes.1),
            ] {
                w.props.0.set(k, v);
            }
            modifiers.push(w);
        }
    }
    if let Some(m) = modifiers.last_mut() {
        m.props.0.set("is_active", true);
    }
    let shown = |mine: &dyn Fn(&String) -> bool| -> Vec<String> {
        dummy.bones.iter().map(|b| &b.name).filter(|n| mine(n)).cloned().collect()
    };
    dummy.collections = vec![
        armature::collection("mmd_shadow", false, shown(&|n| shadows.contains(n))),
        armature::collection("mmd_dummy", false, shown(&|n| !shadows.contains(n))),
    ];

    let mut arm_anim = anim("objects", who.arm, None);
    for (bone, own, morph) in &bone_drives {
        let (e, vars) = sum.of(*morph, 'b', None);
        for (end, factor, tail) in [("ROT", "pi", "_rot"), ("LOC", "100", "")] {
            for (side, sign) in [("min", "-"), ("max", "")] {
                for axis in ["x", "y", "z"] {
                    let con = quoted(&format!("{own}.{end}"));
                    let path = format!("pose.bones[{}].constraints[{con}].to_{side}_{axis}{tail}", quoted(bone));
                    drive(&mut arm_anim, path, format!("{sign}{factor}*({e})"), vars.clone());
                }
            }
        }
    }
    let mut key_anim = anim("shape_keys", "Key", None);
    for (i, _) in model.morphs.iter().enumerate().filter(|(_, m)| matches!(m.offsets, Offsets::Vertex(_))) {
        let (e, vars) = sum.of(i, 'v', None);
        drive(&mut key_anim, format!("key_blocks[{}].value", quoted(&morphs[i])), e, vars);
    }
    let mut all = vec![uv_anim, arm_anim, key_anim];
    for (i, name) in materials.iter().enumerate() {
        let mut a = anim("materials", name, Some("node_tree"));
        for b in material_binds.iter().filter(|b| b.material == i) {
            let morph = morphs.iter().position(|m| *m == b.morph).unwrap_or_default();
            let (e, vars) = sum.of(morph, 'm', None);
            drive(&mut a, format!("nodes[\"mmd_bind.{:03}\"].inputs[0].default_value", b.node), e, vars);
        }
        all.push(a);
    }
    all.retain(|a| !a.drivers.is_empty());
    Bound { sliders, dummy, dummy_pose, cons, modifiers, anim: all, fcurves }
}
