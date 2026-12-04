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

/// What one patch touches.
#[derive(Default)]
struct Touched {
    records: BTreeSet<(String, String)>,
    removed: Vec<(String, String)>,
    anim: BTreeSet<(String, String)>,
    anim_removed: Vec<(String, String)>,
    fcurves: BTreeSet<usize>,
    keys: bool,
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

    fn parent(&mut self, rng: &mut Rng, t: &mut Touched) {
        let names = self.names("objects", |_| true);
        let child = rng.pick(&names).clone();
        // Not under itself.
        let mut below = BTreeSet::from([child.clone()]);
        loop {
            let more = self.names("objects", |o| o["parent"].as_str().is_some_and(|p| below.contains(p)));
            let n = below.len();
            below.extend(more);
            if below.len() == n {
                break;
            }
        }
        let bones = self.armature_bones();
        let i = self.find("objects", &child).unwrap();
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
        t.records.insert(("objects".into(), child));
    }

    fn constrained_empty(&mut self, rng: &mut Rng, t: &mut Touched) {
        let templates: Vec<Value> = self.list("objects").iter().flat_map(|o| o["constraints"].as_array().unwrap().clone()).collect();
        if templates.is_empty() {
            return;
        }
        let bones = self.armature_bones();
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
            _ => {
                for _ in 0..2 + rng.below(3) {
                    let k = rng.below(7);
                    self.change(rng, k, t);
                }
            }
        }
    }

    /// The patch of what `t` touched, as the native backend sends it.
    fn patch(&self, t: &Touched) -> Vec<u8> {
        let mut records = serde_json::Map::new();
        for (kind, name) in &t.records {
            // A record touched, then removed in the same patch, is only removed.
            let Some(i) = self.find(kind, name) else { continue };
            records.entry(kind.clone()).or_insert_with(|| json!([])).as_array_mut().unwrap().push(self.list(kind)[i].clone());
        }
        let anim: Vec<Value> = t.anim.iter().filter_map(|(_, name)| self.anim_of(name).map(|a| self.list("anim")[a].clone())).collect();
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
    assert_eq!(format!("{:?}", a.actions), format!("{:?}", b.actions));
    assert_eq!(format!("{:?}", a.fcurves), format!("{:?}", b.fcurves));
    assert_eq!(format!("{:?}", a.anim), format!("{:?}", b.anim));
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
    v.extend(f.slots.iter().map(|x| x.to_bits()));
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
    assert_eq!(format!("{:?}", ea.unsupported()), format!("{:?}", eb.unsupported()));
    assert_eq!(format!("{:?}", ea.anim().slots()), format!("{:?}", eb.anim().slots()));
    let (mut fa, mut fb) = (ea.new_frame(), eb.new_frame());
    let (mut sa, mut sb) = (ea.state(), eb.state());
    for &f in frames {
        let ra = ea.eval_with(&mut sa, f, &mut fa).map_err(|e| format!("{e:#}"));
        let rb = eb.eval_with(&mut sb, f, &mut fb).map_err(|e| format!("{e:#}"));
        assert_eq!(ra, rb, "frame {f}");
        assert!(bits(&fa) == bits(&fb), "frame {f}: the patched scene's values differ from the text's");
    }
    true
}

/// `n` seeded patches on the scene file in `dir`, chained; how many evaluated (not refused alike).
fn run(dir: &Path, seed: u64, n: usize) -> usize {
    let mut rng = Rng(seed);
    let mut model = Model::read(dir);
    let mut scene = model.reread();
    let start = scene.scene.frame_start as f64;
    let frames = [start, start + 7.5, start + 23.0, start + 61.25, start + 140.0];
    let mut evaluated = 0;
    for p in 0..n {
        let mut t = Touched::default();
        let kind = p % 8;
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
        evaluated += same_values(&patched, &whole, &frames) as usize;
        scene = patched;
    }
    evaluated
}

fn eval_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/eval").join(name).join("scene")
}

#[test]
fn small_scenes() {
    let mut evaluated = 0;
    for (i, name) in ["hidden_and_excluded", "driver_bone_to_shape_key", "keyed_influence", "bone_target_empty"].iter().enumerate() {
        evaluated += run(&eval_dir(name), 0x5EED + i as u64, 50);
    }
    assert!(evaluated > 100, "{evaluated} of 200 patches evaluated");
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
    let evaluated = run(&dir, 0xBE4C, n);
    assert!(evaluated * 2 > n, "{evaluated} of {n} patches evaluated");
}
