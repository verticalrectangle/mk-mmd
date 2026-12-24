#![cfg(all(feature = "scene", feature = "eval"))]
//! `Scene::patch` against the whole text: seeded random changes made to a scene file's `scene.json` (as the native
//! model makes them: objects' channels, parents, new objects with constraints and actions, collection links,
//! removals, drivers, several at once), each sent as a patch to the scene's last version AND written out whole and
//! read again. The two scenes must hold the same records in the same order, and their evaluators must give the
//! same bits on five frames (every object, bone, shape key, camera, curve point, influence, slot, `hide_render`), or
//! fail with the same message. The changes chain: each patch is made on the version the one before gave (curves'
//! memos carried across versions and key buffers). `bench` (ignored: `--ignored`, release) runs on the bench's scene
//! file (`~/mk-scratch/native/scenes/bench13/`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use mkr_rig::eval::Evaluator;
use mkr_rig::frame::Frame;
use mkr_rig::scene::{Keys, Scene};
use serde_json::{Value, json};

/// A small deterministic generator (xorshift64*).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// A value Blender would store (32-bit).
    fn f32(&mut self, lo: f64, hi: f64) -> f64 {
        (lo + (hi - lo) * self.unit()) as f32 as f64
    }
    fn pick<'a, T>(&mut self, v: &'a [T]) -> &'a T {
        &v[self.below(v.len())]
    }
}

/// The scene as the model holds it: `scene.json` and growing key arrays.
struct Model {
    dir: PathBuf,
    doc: Value,
    frame: Vec<f32>,
    value: Vec<f32>,
    interp: Vec<u8>,
    ext_f32: Vec<[f32; 7]>,
    ext_u8: Vec<[u8; 3]>,
    keys: Keys,
    made: usize,
}

fn raw<T: bytemuck::Pod>(path: &Path) -> Vec<T> {
    let bytes = std::fs::read(path).unwrap();
    let mut v = vec![T::zeroed(); bytes.len() / std::mem::size_of::<T>()];
    bytemuck::cast_slice_mut::<T, u8>(&mut v).copy_from_slice(&bytes);
    v
}

/// The bench's IK of an arm and the Limit Rotation of its twist (their targets set by the round).
const IK: &str = r#"{"type":"IK","name":"mk_arm_ik","mute":false,"influence":1.0,"target":null,"subtarget":"","props":{"name":"mk_arm_ik","type":"IK","is_override_data":false,"owner_space":"WORLD","target_space":"WORLD","space_object":null,"space_subtarget":"","mute":false,"enabled":true,"is_valid":true,"active":true,"influence":1.0,"error_location":0.0,"error_rotation":0.0,"target":null,"subtarget":"","iterations":500,"pole_target":null,"pole_subtarget":"","pole_angle":-2.9475345611572266,"weight":1.0,"orient_weight":1.0,"chain_count":3,"use_tail":true,"reference_axis":"BONE","use_location":true,"lock_location_x":true,"lock_location_y":true,"lock_location_z":true,"use_rotation":false,"lock_rotation_x":true,"lock_rotation_y":true,"lock_rotation_z":true,"use_stretch":true,"ik_type":"COPY_POSE","limit_mode":"LIMITDIST_INSIDE","distance":1.0}}"#;
const LIMIT: &str = r#"{"type":"LIMIT_ROTATION","name":"mk_arm_twist_range","mute":false,"influence":1.0,"target":null,"subtarget":"","props":{"name":"mk_arm_twist_range","type":"LIMIT_ROTATION","is_override_data":false,"owner_space":"LOCAL","target_space":"WORLD","space_object":null,"space_subtarget":"","mute":false,"enabled":true,"is_valid":true,"active":false,"influence":1.0,"error_location":0.0,"error_rotation":0.0,"use_limit_x":false,"use_limit_y":true,"use_limit_z":false,"min_x":0.0,"min_y":-1.483529806137085,"min_z":0.0,"max_x":0.0,"max_y":1.483529806137085,"max_z":0.0,"euler_order":"AUTO","use_transform_limit":false,"use_legacy_behavior":false}}"#;

/// What one patch touches.
#[derive(Default)]
struct Touched {
    records: BTreeSet<(String, String)>,
    removed: Vec<(String, String)>,
    anim: BTreeSet<(String, String)>,
    anim_removed: Vec<(String, String)>,
    fcurves: BTreeSet<usize>,
    keys: bool,
    /// Something besides keys, objects' channels, records' parents, constraints and poses changed: an evaluator
    /// cannot be derived.
    structural: bool,
    /// Records appended (new objects, actions, curves, collections) and collections relinked: derivable.
    appended: bool,
    /// Old objects' parents, constraints or poses changed: derivable (their nodes and armatures built again).
    rebuilt: bool,
}

const LINEAR: u8 = 1;
const CONSTANT: u8 = 0;
const BEZIER: u8 = 2;

impl Model {
    fn read(dir: &Path) -> Model {
        let doc: Value = serde_json::from_slice(&std::fs::read(dir.join("scene.json")).unwrap()).unwrap();
        let file = |k: &str| dir.join(doc["arrays"][k]["file"].as_str().unwrap());
        let mut m = Model {
            dir: dir.to_path_buf(),
            frame: raw(&file("key_frame")),
            value: raw(&file("key_value")),
            interp: raw(&file("key_interp")),
            ext_f32: raw(&file("key_ext_f32")),
            ext_u8: raw(&file("key_ext_u8")),
            doc,
            keys: Keys {
                frame: Vec::new().into(),
                value: Vec::new().into(),
                interp: Vec::new().into(),
                ext_f32: Vec::new().into(),
                ext_u8: Vec::new().into(),
            },
            made: 0,
        };
        m.share_keys();
        m
    }

    /// The key arrays as a new buffer (the scene versions share it).
    fn share_keys(&mut self) {
        self.keys = Keys {
            frame: self.frame.clone().into(),
            value: self.value.clone().into(),
            interp: self.interp.clone().into(),
            ext_f32: self.ext_f32.clone().into(),
            ext_u8: self.ext_u8.clone().into(),
        };
    }

    /// The whole text, read again.
    fn reread(&mut self) -> Scene {
        let n = self.frame.len();
        let m = self.ext_f32.len();
        let a = &mut self.doc["arrays"];
        for (k, len) in [("key_frame", n), ("key_value", n), ("key_interp", n), ("key_ext_f32", m), ("key_ext_u8", m)] {
            a[k]["shape"][0] = json!(len);
        }
        let text = serde_json::to_vec(&self.doc).unwrap();
        Scene::from_json(&self.dir, &text, self.keys.clone()).unwrap()
    }

    fn list(&self, kind: &str) -> &Vec<Value> {
        self.doc[kind].as_array().unwrap()
    }
    fn list_mut(&mut self, kind: &str) -> &mut Vec<Value> {
        self.doc[kind].as_array_mut().unwrap()
    }
    fn find(&self, kind: &str, name: &str) -> Option<usize> {
        self.list(kind).iter().position(|r| r["name"] == name)
    }
    fn names(&self, kind: &str, f: impl Fn(&Value) -> bool) -> Vec<String> {
        self.list(kind).iter().filter(|r| f(r)).map(|r| r["name"].as_str().unwrap().to_string()).collect()
    }
    fn new_name(&mut self, what: &str) -> String {
        self.made += 1;
        format!("patch_{what}_{}", self.made)
    }
    fn master(&self) -> String {
        self.list("collections")[0]["name"].as_str().unwrap().to_string()
    }
    fn anim_of(&self, object: &str) -> Option<usize> {
        self.list("anim").iter().position(|a| a["owner"]["collection"] == "objects" && a["owner"]["name"] == object && a["owner"]["embedded"].is_null())
    }

    /// A new F-curve with `n` keys (constant, linear or Bezier with handles), appended; its index.
    fn new_curve(&mut self, rng: &mut Rng, path: &str, index: usize, t: &mut Touched) -> usize {
        let n = 1 + rng.below(6);
        let start = self.frame.len();
        let kind = rng.below(10);
        let code = if kind < 5 { LINEAR } else if kind < 8 { CONSTANT } else { BEZIER };
        let mut f = 1.0f32;
        for _ in 0..n {
            f += 1.0 + rng.below(20) as f32 + if rng.below(3) == 0 { 0.5 } else { 0.0 };
            self.frame.push(f);
            self.value.push(rng.f32(-2.0, 2.0) as f32);
            self.interp.push(code);
        }
        let ext = if code == BEZIER {
            let e = self.ext_f32.len();
            for i in 0..n {
                let (x, y) = (self.frame[start + i], self.value[start + i]);
                self.ext_f32.push([x - 0.4, y - 0.1, x + 0.4, y + 0.2, 1.7, 0.8, 0.0]);
                self.ext_u8.push([0, 0, 0]);
            }
            json!(e)
        } else {
            Value::Null
        };
        let rec = json!({
            "data_path": path, "array_index": index,
            "extrapolation": if rng.below(4) == 0 { "LINEAR" } else { "CONSTANT" },
            "mute": false, "group": null, "auto_smoothing": "NONE", "sampled": false,
            "keys": [start, n], "ext": ext, "modifiers": [], "discrete": false, "integer": false,
        });
        let fcurves = self.list_mut("fcurves");
        fcurves.push(rec);
        let i = fcurves.len() - 1;
        t.fcurves.insert(i);
        t.keys = true;
        i
    }

    /// A new empty, from an existing object's record (a clean slate: no parent, constraints or animation), linked
    /// to the master collection.
    fn new_empty(&mut self, rng: &mut Rng, t: &mut Touched) -> String {
        let name = self.new_name("empty");
        let objects = self.list("objects");
        let mut rec = objects.iter().find(|o| o["type"] == "EMPTY").unwrap_or(&objects[0]).clone();
        let master = self.master();
        rec["name"] = json!(name);
        rec["type"] = json!("EMPTY");
        rec["data"] = Value::Null;
        rec["parent"] = Value::Null;
        rec["parent_type"] = json!("OBJECT");
        rec["parent_bone"] = json!("");
        rec["constraints"] = json!([]);
        rec["modifiers"] = json!([]);
        rec["pose"] = Value::Null;
        rec["in_scene"] = json!(true);
        rec["hide_viewport"] = json!(false);
        rec["hide_render"] = json!(false);
        rec["collections"] = json!([master]);
        rec["location"] = json!([rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0), rng.f32(-3.0, 3.0)]);
        rec["rotation_mode"] = json!("XYZ");
        self.list_mut("objects").push(rec);
        self.list_mut("collections")[0]["objects"].as_array_mut().unwrap().push(json!(name));
        t.records.insert(("objects".into(), name.clone()));
        t.records.insert(("collections".into(), master));
        name
    }

    fn armature_bones(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for o in self.list("objects") {
            if let Some(p) = o["pose"].as_object() {
                for b in p["bones"].as_array().unwrap() {
                    out.push((o["name"].as_str().unwrap().to_string(), b["name"].as_str().unwrap().to_string()));
                }
            }
        }
        out
    }

    // --- the kinds of change ---------------------------------------------------------------------------------------

    fn channel(&mut self, rng: &mut Rng, t: &mut Touched) {
        let names = self.names("objects", |_| true);
        let name = rng.pick(&names).clone();
        let i = self.find("objects", &name).unwrap();
        let o = &mut self.list_mut("objects")[i];
        let k = rng.below(3);
        let field = *rng.pick(&["location", "rotation_euler", "scale", "delta_location"]);
        let v = o[field][k].as_f64().unwrap();
        o[field][k] = json!((v + rng.f32(-0.5, 0.5)) as f32 as f64);
        t.records.insert(("objects".into(), name));
    }

    /// An object and the objects that depend on it (by parent, or a constraint of theirs or of their bones aimed at
    /// it or a pole): what may not be its parent or its constraints' target.
    fn below(&self, name: &str) -> BTreeSet<String> {
        let mut below = BTreeSet::from([name.to_string()]);
        let aims = |c: &Value, set: &BTreeSet<String>| {
            [&c["target"], &c["props"]["target"]["name"], &c["props"]["pole_target"]["name"]].iter().any(|t| t.as_str().is_some_and(|t| set.contains(t)))
        };
        loop {
            let more = self.names("objects", |o| {
                o["parent"].as_str().is_some_and(|p| below.contains(p))
                    || o["constraints"].as_array().unwrap().iter().any(|c| aims(c, &below))
                    || o["pose"]["bones"].as_array().is_some_and(|bs| bs.iter().any(|b| b["constraints"].as_array().unwrap().iter().any(|c| aims(c, &below))))
            });
            let n = below.len();
            below.extend(more);
            if below.len() == n {
                return below;
            }
        }
    }

    fn parent(&mut self, rng: &mut Rng, t: &mut Touched) {
        let names = self.names("objects", |_| true);
        let child = rng.pick(&names).clone();
        self.parent_of(&child, rng, t);
    }

    /// `child` given a parent (an object, a bone, or none), not under itself.
    fn parent_of(&mut self, child: &str, rng: &mut Rng, t: &mut Touched) {
        let names = self.names("objects", |_| true);
        let child = child.to_string();
        let below = self.below(&child);
        let bones = self.armature_bones();
        let i = self.find("objects", &child).unwrap();
        let before = self.list("objects")[i].clone();
        let o = &mut self.list_mut("objects")[i];
        if !bones.is_empty() && rng.below(3) == 0 {
            let (arm, bone) = rng.pick(&bones).clone();
            if below.contains(&arm) {
                return;
            }
            o["parent"] = json!(arm);
            o["parent_type"] = json!("BONE");
            o["parent_bone"] = json!(bone);
        } else if rng.below(5) == 0 {
            o["parent"] = Value::Null;
            o["parent_type"] = json!("OBJECT");
            o["parent_bone"] = json!("");
        } else {
            let to: Vec<&String> = names.iter().filter(|n| !below.contains(*n)).collect();
            if to.is_empty() {
                return;
            }
            o["parent"] = json!(rng.pick(&to));
            o["parent_type"] = json!("OBJECT");
            o["parent_bone"] = json!("");
        }
        t.rebuilt |= self.list("objects")[i] != before;
        t.records.insert(("objects".into(), child));
    }

    /// A constraint from the scene's (objects' and bones') or the bench's IK and Limit Rotation, aimed at an object
    /// or a bone not under any of `avoid`.
    fn constraint(&self, rng: &mut Rng, avoid: &BTreeSet<String>, ik: bool) -> Option<Value> {
        let mut con: Value = if ik {
            serde_json::from_str(IK).unwrap()
        } else {
            let mut templates: Vec<Value> = serde_json::from_str::<Vec<Value>>(&format!("[{LIMIT}]")).unwrap();
            for o in self.list("objects") {
                templates.extend(o["constraints"].as_array().unwrap().iter().filter(|c| c["type"] != "IK").cloned());
                if let Some(p) = o["pose"].as_object() {
                    for b in p["bones"].as_array().unwrap() {
                        templates.extend(b["constraints"].as_array().unwrap().iter().filter(|c| c["type"] != "IK").cloned());
                    }
                }
            }
            rng.pick(&templates).clone()
        };
        let mut under = BTreeSet::new();
        for a in avoid {
            under.extend(self.below(a));
        }
        let objects = self.names("objects", |o| !under.contains(o["name"].as_str().unwrap()) && o["type"] != "ARMATURE");
        let bones: Vec<(String, String)> = self.armature_bones().into_iter().filter(|(a, _)| !under.contains(a)).collect();
        let aim = |rng: &mut Rng, con: &mut Value, key: &str, sub: &str| -> Option<()> {
            let (target, bone) = if !bones.is_empty() && rng.below(2) == 0 {
                rng.pick(&bones).clone()
            } else if !objects.is_empty() {
                (rng.pick(&objects).clone(), String::new())
            } else {
                return None;
            };
            con[key] = json!(target);
            con[sub] = json!(bone);
            con["props"][key] = json!({"id_type": "OBJECT", "name": target});
            con["props"][sub] = json!(bone);
            Some(())
        };
        if con["target"].is_string() || ik {
            aim(rng, &mut con, "target", "subtarget")?;
        }
        if ik && rng.below(2) == 0 {
            let mut pole = json!({});
            aim(rng, &mut pole, "pole_target", "pole_subtarget")?;
            con["props"]["pole_target"] = pole["props"]["pole_target"].take();
            con["props"]["pole_subtarget"] = pole["props"]["pole_subtarget"].take();
        } else if ik {
            con["props"]["pole_target"] = Value::Null;
        }
        if ik {
            con["props"]["chain_count"] = json!(1 + rng.below(3));
        }
        con["name"] = json!(format!("patch_con_{}", rng.below(1 << 20)));
        con["influence"] = json!(rng.f32(0.2, 1.0));
        Some(con)
    }

    /// A recent empty (one an earlier round made, else one made now) given a parent and a constraint to an
    /// object or a bone, as pose rigs a goal or a pole.
    fn rig_empty(&mut self, rng: &mut Rng, t: &mut Touched) {
        let recent = self.names("objects", |o| o["name"].as_str().unwrap().starts_with("patch_empty"));
        let name = if recent.is_empty() || rng.below(4) == 0 {
            t.appended = true;
            self.new_empty(rng, t)
        } else {
            rng.pick(&recent).clone()
        };
        if rng.below(4) != 0 {
            self.parent_of(&name, rng, t);
        }
        if let Some(con) = self.constraint(rng, &BTreeSet::from([name.clone()]), false) {
            let i = self.find("objects", &name).unwrap();
            let cons = self.list_mut("objects")[i]["constraints"].as_array_mut().unwrap();
            if !cons.is_empty() && rng.below(2) == 0 {
                cons.clear();
            }
            cons.push(con);
            t.rebuilt = true;
        }
        t.records.insert(("objects".into(), name));
    }

    /// An IK (with or without a pole) or another constraint added to a bone of one armature, its IK locks maybe
    /// changed, as pose builds an arm's rig.
    fn rig_arm(&mut self, rng: &mut Rng, t: &mut Touched) {
        let arms = self.names("objects", |o| o["pose"].as_object().is_some_and(|p| !p["bones"].as_array().unwrap().is_empty()));
        if arms.is_empty() {
            return;
        }
        let arm = rng.pick(&arms).clone();
        let ik = rng.below(2) == 0;
        let Some(con) = self.constraint(rng, &BTreeSet::from([arm.clone()]), ik) else { return };
        let i = self.find("objects", &arm).unwrap();
        // An IK only where no other IK's tree could share its chain's bones (overlapping trees on different roots
        // are not implemented: the scene would not build at all): none in the subtree of its third parent.
        let data = self.list("objects")[i]["data"].as_str().unwrap().to_string();
        let parents: Vec<Option<usize>> = {
            let dbones = self.list("armatures")[self.find("armatures", &data).unwrap()]["bones"].as_array().unwrap();
            let at = |n: &str| dbones.iter().position(|b| b["name"] == n);
            dbones.iter().map(|b| b["parent"].as_str().and_then(at)).collect()
        };
        let b = rng.below(parents.len());
        if ik {
            let mut top = b;
            for _ in 0..3 {
                top = parents[top].unwrap_or(top);
            }
            let under = |mut x: usize| loop {
                if x == top {
                    return true;
                }
                match parents[x] {
                    Some(p) => x = p,
                    None => return false,
                }
            };
            let pose = self.list("objects")[i]["pose"]["bones"].as_array().unwrap();
            if (0..pose.len()).any(|x| under(x) && pose[x]["constraints"].as_array().unwrap().iter().any(|c| c["type"] == "IK")) {
                return;
            }
        }
        let bones = self.list_mut("objects")[i]["pose"]["bones"].as_array_mut().unwrap();
        bones[b]["constraints"].as_array_mut().unwrap().push(con);
        if rng.below(2) == 0 {
            bones[b]["lock_ik_y"] = json!(true);
        }
        t.rebuilt = true;
        t.records.insert(("objects".into(), arm));
    }

    fn constrained_empty(&mut self, rng: &mut Rng, t: &mut Touched) {
        let templates: Vec<Value> = self.list("objects").iter().flat_map(|o| o["constraints"].as_array().unwrap().clone()).collect();
        if templates.is_empty() {
            return;
        }
        let bones = self.armature_bones();
        t.appended = true;
        let name = self.new_empty(rng, t);
        let mut con = rng.pick(&templates).clone();
        if !bones.is_empty() {
            let (arm, bone) = rng.pick(&bones).clone();
            con["target"] = json!(arm);
            con["subtarget"] = json!(bone);
        }
        con["influence"] = json!(rng.f32(0.2, 1.0));
        let i = self.find("objects", &name).unwrap();
        self.list_mut("objects")[i]["constraints"] = json!([con]);
    }

    fn animated_object(&mut self, rng: &mut Rng, t: &mut Touched) {
        t.appended = true;
        let name = self.new_empty(rng, t);
        let action = self.new_name("action");
        let mut curves = Vec::new();
        let mut custom = serde_json::Map::new();
        for c in 0..50 {
            let (path, index) = if c < 9 {
                ([("location"), ("rotation_euler"), ("scale")][c / 3].to_string(), c % 3)
            } else {
                let p = format!("p{c}");
                custom.insert(p.clone(), json!(0.0));
                (format!("[\"{p}\"]"), 0)
            };
            curves.push(self.new_curve(rng, &path, index, t));
        }
        let i = self.find("objects", &name).unwrap();
        self.list_mut("objects")[i]["custom"] = Value::Object(custom);
        self.list_mut("actions").push(json!({
            "name": action, "id_root": "OBJECT", "frame_range": [1.0, 60.0], "use_frame_range": false,
            "use_cyclic": false, "fcurves": curves,
        }));
        self.list_mut("anim").push(json!({
            "owner": {"collection": "objects", "name": name, "embedded": null}, "action": action,
            "action_blend_type": "REPLACE", "action_extrapolation": "HOLD", "action_influence": 1.0, "use_nla": true,
            "use_tweak_mode": false, "nla_tracks": [], "drivers": [],
        }));
        t.records.insert(("actions".into(), action));
        t.anim.insert(("objects".into(), name));
    }

    fn collection_link(&mut self, rng: &mut Rng, t: &mut Touched) {
        let names = self.names("objects", |_| true);
        let object = rng.pick(&names).clone();
        let coll = self.new_name("coll");
        let master = self.master();
        self.list_mut("collections").push(json!({
            "name": coll, "children": [], "objects": [object], "hide_render": false,
            "hide_viewport": rng.below(3) == 0, "hide_select": false,
        }));
        self.list_mut("collections")[0]["children"].as_array_mut().unwrap().push(json!(coll));
        let i = self.find("objects", &object).unwrap();
        self.list_mut("objects")[i]["collections"].as_array_mut().unwrap().push(json!(coll));
        t.records.insert(("collections".into(), coll));
        t.records.insert(("collections".into(), master));
        t.records.insert(("objects".into(), object));
        t.appended = true;
    }

    fn remove_object(&mut self, rng: &mut Rng, t: &mut Touched) {
        let parents: BTreeSet<String> = self.list("objects").iter().filter_map(|o| o["parent"].as_str().map(String::from)).collect();
        let names = self.names("objects", |o| o["type"] != "ARMATURE");
        let names: Vec<&String> = names.iter().filter(|n| !parents.contains(*n)).collect();
        if names.is_empty() {
            return;
        }
        let name = (*rng.pick(&names)).clone();
        if t.records.contains(&("objects".to_string(), name.clone())) {
            return;
        }
        let i = self.find("objects", &name).unwrap();
        self.list_mut("objects").remove(i);
        let colls = self.names("collections", |c| c["objects"].as_array().unwrap().iter().any(|o| o == name.as_str()));
        for c in colls {
            let i = self.find("collections", &c).unwrap();
            self.list_mut("collections")[i]["objects"].as_array_mut().unwrap().retain(|o| o != name.as_str());
            t.records.insert(("collections".into(), c));
        }
        if let Some(a) = self.anim_of(&name) {
            self.list_mut("anim").remove(a);
            t.anim_removed.push(("objects".into(), name.clone()));
            t.anim.remove(&("objects".to_string(), name.clone()));
        }
        t.removed.push(("objects".into(), name));
        t.structural = true;
    }

    fn driver(&mut self, rng: &mut Rng, t: &mut Touched) {
        let names = self.names("objects", |_| true);
        let owner = rng.pick(&names).clone();
        let source = rng.pick(&names).clone();
        let k = rng.below(3);
        // Not twice on one channel.
        if let Some(a) = self.anim_of(&owner) {
            let fcs = self.list("fcurves");
            if self.list("anim")[a]["drivers"].as_array().unwrap().iter().any(|d| {
                let f = &fcs[d["fcurve"].as_u64().unwrap() as usize];
                f["data_path"] == "location" && f["array_index"] == k
            }) {
                return;
            }
        }
        let fc = self.list("fcurves").len();
        self.list_mut("fcurves").push(json!({
            "data_path": "location", "array_index": k, "extrapolation": "CONSTANT", "mute": false, "group": null,
            "auto_smoothing": "NONE", "sampled": false, "keys": [0, 0], "ext": null, "modifiers": [],
            "discrete": null, "integer": null,
        }));
        t.fcurves.insert(fc);
        let transform = *rng.pick(&["LOC_X", "LOC_Z", "ROT_Y", "SCALE_X"]);
        let driver = json!({
            "fcurve": fc, "type": "SCRIPTED", "expression": "x * 0.5 + 0.25", "use_self": false, "is_valid": true,
            "is_simple_expression": true,
            "variables": [{"name": "x", "type": "TRANSFORMS", "targets": [{
                "id": {"id_type": "OBJECT", "name": source}, "data_path": "", "bone_target": "",
                "transform_type": transform, "rotation_mode": "AUTO", "transform_space": "WORLD_SPACE",
                "context_property": "ACTIVE_SCENE", "use_fallback_value": false, "fallback_value": 0.0,
                "is_fallback_used": false, "value": null}]}],
        });
        match self.anim_of(&owner) {
            Some(a) => self.list_mut("anim")[a]["drivers"].as_array_mut().unwrap().push(driver),
            None => self.list_mut("anim").push(json!({
                "owner": {"collection": "objects", "name": owner, "embedded": null}, "action": null,
                "action_blend_type": "REPLACE", "action_extrapolation": "HOLD", "action_influence": 1.0,
                "use_nla": true, "use_tweak_mode": false, "nla_tracks": [], "drivers": [driver],
            })),
        }
        t.anim.insert(("objects".into(), owner));
        t.structural = true;
    }

    fn change(&mut self, rng: &mut Rng, kind: usize, t: &mut Touched) {
        match kind {
            0 => self.channel(rng, t),
            1 => self.parent(rng, t),
            2 => self.constrained_empty(rng, t),
            3 => self.animated_object(rng, t),
            4 => self.collection_link(rng, t),
            5 => self.remove_object(rng, t),
            6 => self.driver(rng, t),
            7 => {
                for _ in 0..2 + rng.below(3) {
                    let k = *rng.pick(&[0, 1, 2, 3, 4, 5, 6, 10, 11]);
                    self.change(rng, k, t);
                }
            }
            8 => self.keys_write(rng, t),
            9 => {
                // Structure-free, several at once: keys written and objects' channels.
                for _ in 0..2 + rng.below(3) {
                    if rng.below(2) == 0 { self.keys_write(rng, t) } else { self.channel(rng, t) }
                }
            }
            10 => self.rig_empty(rng, t),
            11 => self.rig_arm(rng, t),
            _ => {
                // Rebuilt records, several at once (with channels and keys).
                for _ in 0..2 + rng.below(3) {
                    let k = *rng.pick(&[0, 1, 8, 10, 11]);
                    self.change(rng, k, t);
                }
            }
        }
    }

    /// An existing curve's keys written again (as `set_keys` hands them over): its values moved, its frames and
    /// interpolations kept, appended to the key arrays.
    fn keys_write(&mut self, rng: &mut Rng, t: &mut Touched) {
        let keyed: Vec<usize> = (0..self.list("fcurves").len()).filter(|&i| self.list("fcurves")[i]["keys"][1].as_u64() > Some(0)).collect();
        if keyed.is_empty() {
            return;
        }
        let i = *rng.pick(&keyed);
        let rec = &self.list("fcurves")[i];
        let (s, n) = (rec["keys"][0].as_u64().unwrap() as usize, rec["keys"][1].as_u64().unwrap() as usize);
        let ext = rec["ext"].as_u64().map(|e| e as usize);
        let start = self.frame.len();
        for k in s..s + n {
            self.frame.push(self.frame[k]);
            self.value.push((self.value[k] as f64 + rng.f32(-0.3, 0.3)) as f32);
            self.interp.push(self.interp[k]);
        }
        let new_ext = ext.map(|e| {
            let at = self.ext_f32.len();
            for k in e..e + n {
                self.ext_f32.push(self.ext_f32[k]);
                self.ext_u8.push(self.ext_u8[k]);
            }
            at
        });
        let rec = &mut self.list_mut("fcurves")[i];
        rec["keys"] = json!([start, n]);
        rec["ext"] = json!(new_ext);
        if rng.below(4) == 0 {
            rec["extrapolation"] = json!(if rec["extrapolation"] == "LINEAR" { "CONSTANT" } else { "LINEAR" });
        }
        t.fcurves.insert(i);
        t.keys = true;
    }

    /// The patch of what `t` touched, as the native backend sends it.
    fn patch(&self, t: &Touched) -> Vec<u8> {
        // Each kind's records in the model's order (new ones are appended in the order they were made).
        let mut found: Vec<(&String, usize)> = t.records.iter().filter_map(|(kind, name)| self.find(kind, name).map(|i| (kind, i))).collect();
        found.sort();
        let mut records = serde_json::Map::new();
        for (kind, i) in found {
            records.entry(kind.clone()).or_insert_with(|| json!([])).as_array_mut().unwrap().push(self.list(kind)[i].clone());
        }
        let mut anims: Vec<usize> = t.anim.iter().filter_map(|(_, name)| self.anim_of(name)).collect();
        anims.sort();
        let anim: Vec<Value> = anims.iter().map(|&a| self.list("anim")[a].clone()).collect();
        let fcurves: Vec<Value> = t.fcurves.iter().map(|&i| json!([i, self.list("fcurves")[i]])).collect();
        let removed: Vec<Value> = t.removed.iter().map(|(k, n)| json!([k, n])).collect();
        let anim_removed: Vec<Value> = t.anim_removed.iter().map(|(c, n)| json!([c, n, null])).collect();
        serde_json::to_vec(&json!({
            "records": records, "removed": removed, "anim": anim, "anim_removed": anim_removed, "fcurves": fcurves,
        }))
        .unwrap()
    }
}

/// The records of both scenes: the same, in the same order.
fn same_records(a: &Scene, b: &Scene) {
    fn names<T>(v: &[std::sync::Arc<T>], f: impl Fn(&T) -> &str) -> Vec<String> {
        v.iter().map(|x| f(x).to_string()).collect()
    }
    assert_eq!(names(&a.objects, |x| &x.name), names(&b.objects, |x| &x.name));
    assert_eq!(names(&a.collections, |x| &x.name), names(&b.collections, |x| &x.name));
    assert_eq!(names(&a.armatures, |x| &x.name), names(&b.armatures, |x| &x.name));
    assert_eq!(names(&a.meshes, |x| &x.name), names(&b.meshes, |x| &x.name));
    assert_eq!(names(&a.cameras, |x| &x.name), names(&b.cameras, |x| &x.name));
    fn equal<T: PartialEq + std::fmt::Debug>(what: &str, a: &[std::sync::Arc<T>], b: &[std::sync::Arc<T>]) {
        assert_eq!(a.len(), b.len(), "{what}: counts");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x == y, "{what} {i}:\n{x:?}\n{y:?}");
        }
    }
    equal("action", &a.actions, &b.actions);
    equal("F-curve", &a.fcurves, &b.fcurves);
    equal("animation data", &a.anim, &b.anim);
    equal("object", &a.objects, &b.objects);
    equal("collection", &a.collections, &b.collections);
    for o in &a.objects {
        assert!(std::ptr::eq(a.object(&o.name).unwrap(), &**o), "name index: object '{}'", o.name);
        let p = b.object(&o.name).unwrap();
        assert_eq!(
            (&o.parent, &o.parent_type, &o.parent_bone, o.in_scene, &o.collections, format!("{:?}", o.constraints)),
            (&p.parent, &p.parent_type, &p.parent_bone, p.in_scene, &p.collections, format!("{:?}", p.constraints)),
            "object '{}'",
            o.name
        );
        assert_eq!(format!("{:?}", (o.location, o.rotation_euler, o.scale, o.delta_location)), format!("{:?}", (p.location, p.rotation_euler, p.scale, p.delta_location)));
    }
    for x in &a.actions {
        assert!(std::ptr::eq(a.action(&x.name).unwrap(), &**x));
    }
    for ad in &a.anim {
        let o = &ad.owner;
        assert!(std::ptr::eq(a.anim_of(&o.collection, &o.name, o.embedded.as_deref()).unwrap(), &**ad));
    }
}

fn bits(f: &Frame) -> Vec<u64> {
    let mut v = Vec::new();
    let m = |v: &mut Vec<u64>, x: &mkr_rig::math::DMat4| v.extend(x.to_cols_array().iter().map(|x| x.to_bits()));
    f.matrix_world.iter().for_each(|x| m(&mut v, x));
    f.bones.iter().flatten().for_each(|x| m(&mut v, x));
    v.extend(f.hide_render.iter().map(|&x| x as u64));
    v.extend(f.shape_keys.iter().flatten().map(|x| x.to_bits()));
    v.extend(f.cameras.iter().flatten().map(|x| x.to_bits()));
    v.extend(f.curves.iter().flatten().flatten().map(|x| x.to_bits()));
    v.extend(f.influences.iter().map(|x| x.to_bits()));
    v
}

/// Both scenes' evaluators: the same outputs on five frames, or the same refusal.
fn same_values(a: &Scene, b: &Scene, frames: &[f64]) -> bool {
    let (ea, eb) = (Evaluator::new(a, false), Evaluator::new(b, false));
    let (ea, eb) = match (ea, eb) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(x), Err(y)) => {
            assert_eq!(format!("{x:#}"), format!("{y:#}"));
            return false;
        }
        (x, y) => panic!("one evaluator only: {:?} / {:?}", x.err(), y.err()),
    };
    same_eval(&ea, &eb, frames);
    true
}

/// Two evaluators: the same `unsupported`, the same slots (matched by key: a derived evaluator appends its new slots)
/// and the same bits on `frames`.
fn same_eval(ea: &Evaluator, eb: &Evaluator, frames: &[f64]) {
    assert_eq!(format!("{:?}", ea.unsupported()), format!("{:?}", eb.unsupported()));
    let keyed = |e: &Evaluator| -> Vec<(String, usize)> {
        let mut k: Vec<(String, usize)> = e.anim().slots().iter().enumerate().map(|(i, s)| (format!("{:?}", s), i)).collect();
        k.sort();
        k
    };
    let (ka, kb) = (keyed(ea), keyed(eb));
    let only = |a: &[(String, usize)], b: &[(String, usize)]| -> Vec<String> { a.iter().filter(|x| !b.iter().any(|y| y.0 == x.0)).map(|x| x.0.clone()).collect() };
    assert!(ka.iter().map(|x| &x.0).eq(kb.iter().map(|x| &x.0)), "the slot lists differ: {:?} against {:?}", only(&ka, &kb), only(&kb, &ka));
    let (mut fa, mut fb) = (ea.new_frame(), eb.new_frame());
    let (mut sa, mut sb) = (ea.state(), eb.state());
    for &f in frames {
        let ra = ea.eval_with(&mut sa, f, &mut fa).map_err(|e| format!("{e:#}"));
        let rb = eb.eval_with(&mut sb, f, &mut fb).map_err(|e| format!("{e:#}"));
        assert_eq!(ra, rb, "frame {f}");
        assert!(bits(&fa) == bits(&fb), "frame {f}: the values differ");
        for ((s, i), (_, j)) in ka.iter().zip(&kb) {
            assert_eq!(fa.slots[*i].to_bits(), fb.slots[*j].to_bits(), "frame {f}: slot {s}");
        }
    }
}

/// What a run saw.
#[derive(Default, Debug)]
struct Counts {
    /// Patches whose two evaluators were compared (not refused alike).
    evaluated: usize,
    /// Structure-free rounds, and those whose evaluator was derived (and compared with the whole one).
    free: usize,
    derived: usize,
    /// Rounds that changed structure (each asserted to take the whole build).
    structural: usize,
    /// Rounds that append records (and change nothing old but channels, keys and collections), and those derived.
    appended: usize,
    appended_derived: usize,
    /// Rounds that change old objects' parents, constraints or poses (and append or change nothing else structural),
    /// and those derived.
    rebuilt: usize,
    rebuilt_derived: usize,
}

/// `n` seeded patches on the scene file in `dir`, chained. Each patch: the patched scene against the whole text;
/// and the evaluator derived from the version before's against the one built whole for the patched scene.
fn run(dir: &Path, seed: u64, n: usize) -> Counts {
    let mut rng = Rng(seed);
    let mut model = Model::read(dir);
    let mut scene = model.reread();
    let start = scene.scene.frame_start as f64;
    let frames = [start, start + 7.5, start + 23.0, start + 61.25, start + 140.0];
    let mut c = Counts::default();
    for p in 0..n {
        let mut t = Touched::default();
        let kind = p % 13;
        model.change(&mut rng, kind, &mut t);
        let text = model.patch(&t);
        if t.keys {
            model.share_keys();
        }
        let patched = scene
            .patch(&text, t.keys.then(|| model.keys.clone()))
            .unwrap_or_else(|e| panic!("patch {p} (kind {kind}): {e:#}\n{}", String::from_utf8_lossy(&text)));
        let whole = model.reread();
        same_records(&patched, &whole);
        c.evaluated += same_values(&patched, &whole, &frames) as usize;
        if let Ok(before) = Evaluator::new(&scene, false) {
            let derived = before.derive(&patched);
            if t.structural {
                assert!(derived.is_none(), "patch {p} (kind {kind}) changes structure: derived nonetheless");
                c.structural += 1;
            } else {
                let counted = if t.rebuilt {
                    (&mut c.rebuilt, &mut c.rebuilt_derived)
                } else if t.appended {
                    (&mut c.appended, &mut c.appended_derived)
                } else {
                    (&mut c.free, &mut c.derived)
                };
                *counted.0 += 1;
                if let Some(d) = derived {
                    same_eval(&d, &Evaluator::new(&patched, false).unwrap(), &frames);
                    *counted.1 += 1;
                }
            }
        }
        scene = patched;
    }
    c
}

fn eval_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/eval").join(name).join("scene")
}

#[test]
fn small_scenes() {
    let mut all = Counts::default();
    for (i, name) in ["hidden_and_excluded", "driver_bone_to_shape_key", "keyed_influence", "bone_target_empty"].iter().enumerate() {
        let c = run(&eval_dir(name), 0x5EED + i as u64, 50);
        all.evaluated += c.evaluated;
        all.free += c.free;
        all.derived += c.derived;
        all.structural += c.structural;
        all.appended += c.appended;
        all.appended_derived += c.appended_derived;
        all.rebuilt += c.rebuilt;
        all.rebuilt_derived += c.rebuilt_derived;
    }
    eprintln!("{all:?}");
    assert!(all.evaluated > 80, "{all:?}");
    assert!(
        all.structural > 15 && all.derived * 4 > all.free * 3 && all.appended_derived * 2 > all.appended && all.rebuilt_derived * 2 > all.rebuilt,
        "{all:?}"
    );
}

/// Animation data given to an object the version before had none for (a stage keying an object, an armature's bones
/// too, after the scene was sampled): each object's action data taken out of the scene file and patched back in. The
/// derived evaluator moves it as the one built whole does, and says a cut of the old one is no cut of it (the old
/// cut has no slot of its curves).
#[test]
fn first_animation_of_an_old_object() {
    let (mut objects, mut armatures) = (0, 0);
    for name in ["keyed_influence", "bone_target_empty", "cross_armature", "scaled_bone_parent"] {
        let mut model = Model::read(&eval_dir(name));
        let doc = model.doc.clone();
        let start = model.reread().scene.frame_start as f64;
        let frames = [start, start + 7.5, start + 23.0, start + 61.25, start + 140.0];
        for (i, ad) in doc["anim"].as_array().unwrap().iter().enumerate() {
            let plain = ad["drivers"].as_array().unwrap().is_empty() && ad["nla_tracks"].as_array().unwrap().is_empty();
            if ad["owner"]["collection"] != "objects" || ad["action"].is_null() || !plain {
                continue;
            }
            model.doc = doc.clone();
            let taken = model.doc["anim"].as_array_mut().unwrap().remove(i);
            let before = model.reread();
            model.doc["anim"].as_array_mut().unwrap().push(taken);  // a patch appends it: the whole text so
            let whole = model.reread();
            let owner = ad["owner"]["name"].as_str().unwrap();
            let rec = model.list("objects").iter().find(|o| o["name"] == owner).unwrap().clone();
            let text = serde_json::to_vec(&json!({"records": {"objects": [rec]}, "anim": [ad]})).unwrap();
            let patched = before.patch(&text, None).unwrap();
            same_records(&patched, &whole);
            let ev = Evaluator::new(&before, false).unwrap();
            let (derived, cuts_hold) = ev.derive_cuts(&patched).unwrap_or_else(|| panic!("{name} '{owner}': not derived"));
            assert!(!cuts_hold, "{name} '{owner}': the old cuts kept");
            same_eval(&derived, &Evaluator::new(&whole, false).unwrap(), &frames);
            if rec["type"] == "ARMATURE" {
                armatures += 1;
            } else {
                objects += 1;
            }
        }
    }
    assert!(objects >= 3 && armatures >= 3, "{objects} objects, {armatures} armatures");
}

/// More curves on an action an object plays: its bones (or itself) take their channels from them, at once.
#[test]
fn an_action_grows() {
    let (mut objects, mut armatures) = (0, 0);
    for name in ["keyed_influence", "bone_target_empty", "cross_armature", "scaled_bone_parent"] {
        let mut model = Model::read(&eval_dir(name));
        let doc = model.doc.clone();
        let whole = model.reread();
        let start = whole.scene.frame_start as f64;
        let frames = [start, start + 7.5, start + 23.0, start + 61.25, start + 140.0];
        for ad in doc["anim"].as_array().unwrap() {
            let plain = ad["drivers"].as_array().unwrap().is_empty() && ad["nla_tracks"].as_array().unwrap().is_empty();
            if ad["owner"]["collection"] != "objects" || ad["action"].is_null() || !plain {
                continue;
            }
            let at = doc["actions"].as_array().unwrap().iter().position(|a| a["name"] == ad["action"]).unwrap();
            let n = doc["actions"][at]["fcurves"].as_array().unwrap().len();
            for had in [0, 1, n / 2, n - 1] {
                model.doc = doc.clone();
                model.doc["actions"][at]["fcurves"].as_array_mut().unwrap().truncate(had);
                let before = model.reread();
                let ev = Evaluator::new(&before, false).unwrap();
                let (derived, cuts_hold) = ev.derive_cuts(&whole).unwrap_or_else(|| panic!("{name} {}: not derived", ad["owner"]["name"]));
                assert!(!cuts_hold);
                same_eval(&derived, &Evaluator::new(&whole, false).unwrap(), &frames);
            }
            let owner = doc["objects"].as_array().unwrap().iter().find(|o| o["name"] == ad["owner"]["name"]).unwrap();
            if owner["type"] == "ARMATURE" {
                armatures += 1;
            } else {
                objects += 1;
            }
        }
    }
    assert!(objects >= 3 && armatures >= 3, "{objects} objects, {armatures} armatures");
}

/// More curves on an action shape keys play, a driver having read the block they now write as a constant, by way of the
/// object whose data the keys are: the evaluator says it cannot be derived, or the driver follows them.
#[test]
fn a_driver_reads_what_an_action_grows_by() {
    let mut model = Model::read(&eval_dir("hidden_and_excluded"));
    let mut tried = 0;
    for a in model.doc["anim"].as_array_mut().unwrap() {
        let Some(of) = a["owner"]["name"].as_str().and_then(|n| n.strip_suffix("_driven")).map(str::to_owned) else { continue };
        let v = &mut a["drivers"][0]["variables"][0];
        v["type"] = json!("SINGLE_PROP");
        let t = &mut v["targets"][0];
        t["id"]["name"] = json!(format!("{of}_Keys"));
        t["data_path"] = json!("data.shape_keys.key_blocks[\"k\"].value");
        t["value"] = json!(0.0);
    }
    let doc = model.doc.clone();
    let whole = model.reread();
    let start = whole.scene.frame_start as f64;
    let frames = [start, start + 7.5, start + 23.0, start + 61.25];
    for ad in doc["anim"].as_array().unwrap() {
        if ad["owner"]["collection"] != "shape_keys" {
            continue;
        }
        let at = doc["actions"].as_array().unwrap().iter().position(|a| a["name"] == ad["action"]).unwrap();
        model.doc = doc.clone();
        model.doc["actions"][at]["fcurves"].as_array_mut().unwrap().clear();
        let before = model.reread();
        if let Some((derived, _)) = Evaluator::new(&before, false).unwrap().derive_cuts(&whole) {
            same_eval(&derived, &Evaluator::new(&whole, false).unwrap(), &frames);
        }
        tried += 1;
    }
    assert!(tried == 3, "{tried} shape keys played");
}

/// Cameras made and keyed (they, and their lens), the scene's camera, its frame and a text it keeps changed: the evaluator takes them in, and
/// a cut of the old one still holds.
#[test]
fn new_cameras() {
    let mut model = Model::read(&eval_dir("keyed_influence"));
    let before = model.reread();
    let other: Value = serde_json::from_slice(&std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/values/scene_1/scene.json")).unwrap()).unwrap();
    let mut lens = other["cameras"].as_array().unwrap().iter().find(|c| c["name"] == "PlainData").unwrap().clone();
    let mut ob = other["objects"].as_array().unwrap().iter().find(|o| o["name"] == "Plain").unwrap().clone();
    let doc = &mut model.doc;
    let played = doc["anim"].as_array().unwrap().iter()
        .find(|a| a["owner"]["collection"] == "objects" && !a["action"].is_null() && a["drivers"].as_array().unwrap().is_empty()).unwrap().clone();
    let mut action = doc["actions"].as_array().unwrap().iter().find(|a| a["name"] == played["action"]).unwrap().clone();
    for name in ["Shot", "Shot.001"] {
        lens["name"] = json!(name);
        ob["name"] = json!(name);
        ob["data"] = json!(name);
        doc["cameras"].as_array_mut().unwrap().push(lens.clone());
        doc["objects"].as_array_mut().unwrap().push(ob.clone());
        // Each its own action: a place, a lens, on the first keys of the scene's.
        for (kind, path) in [("objects", "location"), ("cameras", "lens")] {
            let mut c = doc["fcurves"][action["fcurves"][0].as_u64().unwrap() as usize].clone();
            c["data_path"] = json!(path);
            c["array_index"] = json!(0);
            let at = doc["fcurves"].as_array().unwrap().len();
            doc["fcurves"].as_array_mut().unwrap().push(c);
            let of = format!("{name}_{kind}");
            action["name"] = json!(of);
            action["fcurves"] = json!([at]);
            doc["actions"].as_array_mut().unwrap().push(action.clone());
            action["fcurves"] = json!([0]);
            let mut a = played.clone();
            a["owner"] = json!({"collection": kind, "name": name, "embedded": null});
            a["action"] = json!(of);
            doc["anim"].as_array_mut().unwrap().push(a);
        }
    }
    doc["scene"]["camera"] = json!("Shot");
    doc["scene"]["custom"]["mk_shots"] = json!("[]");
    doc["scene"]["frame_current"] = json!(doc["scene"]["frame_current"].as_i64().unwrap() + 5);
    let whole = model.reread();
    let start = whole.scene.frame_start as f64;
    let ev = Evaluator::new(&before, false).unwrap();
    let (derived, cuts_hold) = ev.derive_cuts(&whole).expect("derived");
    assert!(cuts_hold);
    assert_eq!(derived.layout().cameras.len(), before.cameras.len() + 2);
    let built = Evaluator::new(&whole, false).unwrap();
    assert_eq!((derived.work(), derived.ik_objects(), derived.exact_objects()), (built.work(), built.ik_objects(), built.exact_objects()));
    same_eval(&derived, &built, &[start, start + 7.5, start + 23.0, start + 61.25]);
}

#[test]
fn refusals() {
    let sc = Scene::read(eval_dir("keyed_influence")).unwrap();
    let err = |text: &str| format!("{:#}", sc.patch(text.as_bytes(), None).err().unwrap());
    assert!(err(r#"{"records": {"nodes": []}}"#).starts_with("patch:"));
    assert!(err(r#"{"removed": [["objects", "nobody"]]}"#).contains("no object 'nobody'"));
    assert!(err(r#"{"removed": [["fcurves", "x"]]}"#).contains("fcurves"));
    let n = sc.fcurves.len();
    let fc = r#"{"data_path": "location", "array_index": 0, "extrapolation": "CONSTANT", "mute": false, "group": null, "auto_smoothing": "NONE", "sampled": false, "keys": [0, 1], "ext": null, "modifiers": []}"#;
    assert!(err(&format!(r#"{{"fcurves": [[{}, {fc}]]}}"#, n + 1)).contains(&format!("F-curve {} of {n}", n + 1)));
    let far = fc.replace("[0, 1]", "[0, 100000000]");
    assert!(err(&format!(r#"{{"fcurves": [[{n}, {far}]]}}"#)).contains("keys out of range"));
    // The version before is left as it is.
    let o = sc.objects[0].clone();
    let mut rec: Value = serde_json::from_slice(&std::fs::read(eval_dir("keyed_influence").join("scene.json")).unwrap()).unwrap();
    let mut r0 = rec["objects"][0].take();
    r0["location"][0] = json!(123.0);
    let next = sc.patch(&serde_json::to_vec(&json!({"records": {"objects": [r0]}})).unwrap(), None).unwrap();
    assert_eq!(next.objects[0].location[0], 123.0);
    assert_eq!(sc.objects[0].location, o.location);
    assert!(std::sync::Arc::ptr_eq(&next.fcurves[0], &sc.fcurves[0]));
}

#[test]
#[ignore]
fn bench() {
    let dir = PathBuf::from(std::env::var("HOME").unwrap()).join("mk-scratch/native/scenes/bench13");
    let n: usize = std::env::var("PATCHES").ok().and_then(|s| s.parse().ok()).unwrap_or(100);
    let c = run(&dir, 0xBE4C, n);
    eprintln!("{c:?}");
    assert!(
        c.evaluated * 2 > n && c.derived * 4 > c.free * 3 && c.appended_derived * 2 > c.appended && c.rebuilt_derived * 2 > c.rebuilt,
        "{c:?}"
    );
}
