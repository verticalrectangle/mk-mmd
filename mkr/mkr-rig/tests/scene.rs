#![cfg(feature = "scene")]
//! The scene file reader against `tests/data/scene/small/`, which `tests/blender/scene_cases.py` dumped from a scene
//! it built in Blender, and the values it read back from Blender (`small_expect.json`). `bench13` (ignored: run with
//! `--ignored`) reads the bench's scene file from `~/mk-scratch/native/scenes/bench13/` and checks its counts against
//! the bench's inventory.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use mkr_rig::math::mat4_rows;
use mkr_rig::scene::{Easing, Generic, Interp, Scene};
use serde_json::Value;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/scene")
}

fn expect() -> Value {
    serde_json::from_slice(&std::fs::read(data().join("small_expect.json")).unwrap()).unwrap()
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn f64s(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

#[test]
fn small_structure() {
    let s = Scene::read(data().join("small")).unwrap();
    let e = expect();
    assert_eq!((s.scene.frame_start, s.scene.frame_end, s.scene.fps), (1, 48, 30));
    let rb = s.scene.rigidbody_world.as_ref().unwrap();
    assert!(!rb.enabled);
    assert_eq!((rb.frame_end, rb.objects), (40, 0));
    assert_eq!(rb.nested("point_cache").unwrap().i64("frame_end").unwrap(), 40);
    assert_eq!(s.view_layers.len(), 1);
    assert_eq!(s.view_layers[0].hidden, ["Pole"]);
    // The scene's settings, the world and material slots.
    assert_eq!(s.scene.render.i64("resolution_x").unwrap(), 640);
    assert_eq!(s.scene.render.nested("image_settings").unwrap().str("color_management").unwrap(), "FOLLOW_SCENE");
    assert_eq!(s.scene.view_settings.str("view_transform").unwrap(), "Standard");
    assert!(s.scene.view_settings.nested("curve_mapping").is_ok());
    assert_eq!(s.scene.eevee.i64("taa_render_samples").unwrap(), 16);
    assert!(s.scene.display.nested("shading").unwrap().bool("show_backface_culling").unwrap());
    assert_eq!(s.scene.world.as_deref(), Some("Sky"));
    let sky = &s.worlds[0];
    assert_eq!((sky.name.as_str(), sky.use_nodes), ("Sky", true));
    assert!(sky.tree.is_some() && sky.groups.contains_key("SkyTint"));
    let face = s.object("Face").unwrap();
    let slots: Vec<(&str, Option<&str>)> =
        face.material_slots.iter().map(|m| (m.link.as_str(), m.material.as_deref())).collect();
    assert_eq!(slots, [("DATA", Some("Skin")), ("OBJECT", Some("Paint"))]);
    assert_eq!(s.materials.len(), 2);

    let mut names: Vec<&str> = s.objects.iter().map(|o| o.name.as_str()).collect();
    names.sort();
    let want: Vec<&str> = e["objects"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(names, want);
    assert!(s.objects.iter().all(|o| o.in_scene));

    let rig = s.object("Rig").unwrap();
    assert_eq!(rig.kind, "ARMATURE");
    let arm = s.armature(rig.data.as_deref().unwrap()).unwrap();
    let bones: Vec<&str> = arm.bones.iter().map(|b| b.name.as_str()).collect();
    let want: Vec<&str> = e["bones"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(bones, want);
    let lower = arm.bones.iter().find(|b| b.name == "lower").unwrap();
    assert_eq!(lower.parent.as_deref(), Some("upper"));
    assert!(lower.use_connect);
    let side = arm.bones.iter().find(|b| b.name == "side").unwrap();
    assert_eq!(side.inherit_scale, "NONE_LEGACY");
    assert_eq!(side.matrix_local.to_vec(), f64s(&e["side_matrix_local"]));

    let pose = rig.pose.as_ref().unwrap();
    assert_eq!(pose.bones.len(), 5);
    let pb = |n: &str| pose.bones.iter().find(|b| b.name == n).unwrap();
    assert_eq!(pb("lower").lock_ik(), [false, true, false]);
    assert_eq!(pb("upper").use_ik_limit(), [true, false, false]);
    assert_eq!(pb("upper").ik_min_x as f32, -0.7);

    // A constraint's generic properties, and the error naming a missing one.
    let ik = &pb("tip").constraints[0];
    assert_eq!((ik.kind.as_str(), ik.target.as_deref()), ("IK", Some("Goal")));
    assert_eq!(ik.i64("chain_count").unwrap(), e["ik_chain_count"].as_i64().unwrap());
    assert_eq!(ik.f64("pole_angle").unwrap(), e["ik_pole_angle"].as_f64().unwrap());
    assert_eq!(ik.id("pole_target").unwrap().unwrap().name, "Pole");
    assert_eq!(ik.str("ik_type").unwrap(), "COPY_POSE");
    let err = ik.f64("no_such_setting").unwrap_err().to_string();
    assert!(err.contains("no_such_setting") && err.contains("IK"), "{err}");
    assert!(ik.f64("ik_type").is_err());
    let cr = &pb("side").constraints[0];
    assert_eq!(cr.kind, "COPY_ROTATION");
    assert_eq!(cr.str("mix_mode").unwrap(), e["copy_rotation_mix_mode"].as_str().unwrap());
    assert_eq!(cr.influence, e["copy_rotation_influence"].as_f64().unwrap());
    assert_eq!(cr.str("owner_space").unwrap(), "LOCAL");

    let holder = s.object("Holder").unwrap();
    assert_eq!((holder.parent.as_deref(), holder.parent_type.as_str()), (Some("Rig"), "BONE"));
    assert_eq!(holder.parent_bone, e["holder_parent_bone"].as_str().unwrap());
    assert_eq!(holder.matrix_parent_inverse.to_vec(), f64s(&e["holder_parent_inverse"]));
    assert_eq!(holder.str("empty_display_type").unwrap(), "PLAIN_AXES");
    // A custom property named like a built-in one is kept, and a driver reads it.
    assert_eq!(holder.custom.f64("color").unwrap(), e["holder_color"].as_f64().unwrap());
    let cam_ad = s.anim_of("cameras", "LensData", None).unwrap();
    let d = cam_ad.drivers.iter().find(|d| s.fcurves[d.fcurve].data_path == "shift_y").unwrap();
    let t = &d.variables[0].targets[0];
    assert_eq!((t.id.as_ref().unwrap().name.as_str(), t.data_path.as_str()), ("Holder", "[\"color\"]"));
    assert_eq!(t.value.as_ref().unwrap().as_f64(), e["holder_color"].as_f64());

    let cam = s.camera(s.object("Cam").unwrap().data.as_deref().unwrap()).unwrap();
    assert_eq!(cam.f64("shift_x").unwrap() as f32, 0.1);
    let dof = cam.nested("dof").unwrap();
    assert!(dof.bool("use_dof").unwrap());
    assert_eq!(dof.id("focus_object").unwrap().unwrap().name, "Goal");

    let face = s.object("Face").unwrap();
    let keys = s.shape_keys_of(face).unwrap().unwrap();
    let blocks: Vec<&str> = keys.blocks.iter().map(|b| b.name.as_str()).collect();
    let want: Vec<&str> = e["shape_blocks"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    assert_eq!(blocks, want);
    assert_eq!(keys.blocks[1].slider_max, 2.0);
    assert_eq!(keys.blocks[2].relative_key.as_deref(), Some("Basis"));
    assert_eq!(keys.user.as_ref().unwrap().name, "FaceData");

    let wire = s.object("Wire").unwrap();
    let hook = &wire.modifiers[0];
    assert_eq!(hook.kind, "HOOK");
    assert_eq!(hook.i64s("vertex_indices").unwrap(), vec![1]);
    assert_eq!(hook.id("object").unwrap().unwrap().name, "HookHandle");
    let m = hook.mat4("matrix_inverse").unwrap();
    assert_eq!(m.w_axis.x, -1.0);
    assert_eq!(m.w_axis.z as f32, -0.1);
    assert_eq!(m, mat4_rows(&hook.f64s("matrix_inverse").unwrap().try_into().unwrap()));
    assert_eq!(hook.vec3("center").unwrap().x, 1.0);
    let cu = s.curve(wire.data.as_deref().unwrap()).unwrap();
    assert_eq!(cu.f64("bevel_depth").unwrap() as f32, 0.02);
    assert_eq!(cu.splines.len(), 1);
    assert_eq!(cu.splines[0].kind, "POLY");
    let pts: Vec<Vec<f64>> = cu.splines[0].points.iter().map(|p| p.co.to_vec()).collect();
    let want: Vec<Vec<f64>> = e["curve_points"].as_array().unwrap().iter().map(f64s).collect();
    assert_eq!(pts, want);

    // The Bezier curve: points, handles and their types.
    let arc = s.curve(s.object("Arc").unwrap().data.as_deref().unwrap()).unwrap();
    assert_eq!(arc.splines[0].kind, "BEZIER");
    let bez = &arc.splines[0].bezier_points;
    let want = e["arc_bezier"].as_array().unwrap();
    assert_eq!(bez.len(), want.len());
    for (p, w) in bez.iter().zip(want) {
        assert_eq!(p.co.to_vec(), f64s(&w[0]));
        assert_eq!(p.handle_left.to_vec(), f64s(&w[1]));
        assert_eq!(p.handle_right.to_vec(), f64s(&w[2]));
        assert_eq!((p.handle_left_type.as_str(), p.handle_right_type.as_str()), (w[3].as_str().unwrap(), w[4].as_str().unwrap()));
        assert_eq!(p.tilt, w[5].as_f64().unwrap());
    }
    assert_eq!(bez[1].handle_left_type, "FREE");

    // Custom properties' hard ranges.
    let switch = s.object("Switch").unwrap();
    for (k, r) in e["switch_ranges"].as_object().unwrap() {
        assert_eq!(switch.custom_ranges[k].to_vec(), f64s(r), "{k}");
    }
    assert_eq!(switch.custom.i64("level").unwrap(), e["switch_level"].as_i64().unwrap());
    // Custom properties' UI defaults, scalars and arrays.
    let want = e["switch_defaults"].as_object().unwrap();
    assert_eq!(switch.custom_defaults.i64("level").unwrap(), 2);
    assert_eq!(switch.custom_defaults.f64("gain").unwrap(), 0.25);
    assert_eq!(switch.custom_defaults.f64s("tint").unwrap(), f64s(&want["tint"]));
    for (k, v) in want {
        assert_eq!(switch.custom_defaults.get(k).unwrap(), v, "{k}");
    }
}

#[test]
fn small_animation() {
    let s = Scene::read(data().join("small")).unwrap();
    let e = expect();

    // The armature's action: a curve with constant, linear, Bezier and Back keys.
    let ad = s.anim_of("objects", "Rig", None).unwrap();
    let act = s.action(ad.action.as_deref().unwrap()).unwrap();
    assert_eq!(act.name, e["rig_action"].as_str().unwrap());
    assert_eq!(act.fcurves.len() as u64, e["rig_action_fcurves"].as_u64().unwrap());
    let fi = *act
        .fcurves
        .iter()
        .find(|&&i| s.fcurves[i].data_path == "pose.bones[\"upper\"].rotation_quaternion" && s.fcurves[i].array_index == 0)
        .unwrap();
    let k = s.keys(fi);
    assert_eq!(k.len(), 4);
    for (i, co) in e["quat_w_keys"].as_array().unwrap().iter().enumerate() {
        assert_eq!([k.frame[i], k.value[i]].to_vec(), f32s(co));
    }
    let interp: Vec<Interp> = k.interp.iter().map(|&c| Interp::from_code(c).unwrap()).collect();
    assert_eq!(interp, [Interp::Constant, Interp::Linear, Interp::Bezier, Interp::Back]);
    let ext = k.ext.unwrap();
    let h = e["quat_w_bezier_handles"].as_array().unwrap();
    assert_eq!(ext.handle_left(2).to_vec(), f32s(&h[0]));
    assert_eq!(ext.handle_right(2).to_vec(), f32s(&h[1]));
    assert_eq!(ext.easing(3).unwrap(), Easing::Out);
    assert_eq!(ext.back(3), e["quat_w_back"][1].as_f64().unwrap() as f32);
    // A curve of linear keys only keeps no handles.
    let dancer = s.anim_of("objects", "Dancer", None).unwrap();
    let step_a = s.action("StepA").unwrap();
    assert!(s.keys(step_a.fcurves[0]).ext.is_none());

    // The IK's keyed influence is a curve of the armature's action.
    assert!(act.fcurves.iter().any(|&i| s.fcurves[i].data_path == "pose.bones[\"tip\"].constraints[\"IK\"].influence"));

    // The camera's keyed lens.
    let cam = s.anim_of("cameras", "LensData", None).unwrap();
    let lens = s.action(cam.action.as_deref().unwrap()).unwrap();
    let fc = &s.fcurves[lens.fcurves[0]];
    assert_eq!(fc.data_path, "lens");
    let k = s.curve_keys(fc);
    let want: Vec<Vec<f32>> = e["lens_keys"].as_array().unwrap().iter().map(f32s).collect();
    assert_eq!((0..k.len()).map(|i| vec![k.frame[i], k.value[i]]).collect::<Vec<_>>(), want);

    // The driven shape key.
    let key = s.anim_of("shape_keys", "FaceKeys", None).unwrap();
    assert_eq!(key.drivers.len(), 1);
    let d = &key.drivers[0];
    assert_eq!(s.fcurves[d.fcurve].data_path, "key_blocks[\"Frown\"].value");
    assert_eq!((d.kind.as_str(), d.expression.as_str()), ("SCRIPTED", e["driver_expression"].as_str().unwrap()));
    let v = &d.variables[0];
    assert_eq!((v.name.as_str(), v.kind.as_str()), ("v", "SINGLE_PROP"));
    let t = &v.targets[0];
    assert_eq!(t.id.as_ref().unwrap().id_type, "KEY");
    assert_eq!(t.data_path, "key_blocks[\"Smile\"].value");
    assert_eq!(t.value.as_ref().unwrap().as_f64().unwrap(), 1.5);
    assert!(s.action(key.action.as_deref().unwrap()).is_ok());

    // The curve's keyed point.
    let wire = s.anim_of("curves", "WireData", None).unwrap();
    let pts = s.action(wire.action.as_deref().unwrap()).unwrap();
    assert_eq!(pts.fcurves.len(), 4);
    assert!(pts.fcurves.iter().all(|&i| s.fcurves[i].data_path == "splines[0].points[2].co"));

    // The NLA track and its two strips.
    assert!(dancer.action.is_none());
    assert_eq!(dancer.nla_tracks.len(), 1);
    let track = &dancer.nla_tracks[0];
    assert_eq!(track.name, "Moves");
    let want = e["strips"].as_array().unwrap();
    assert_eq!(track.strips.len(), want.len());
    for (st, w) in track.strips.iter().zip(want) {
        assert_eq!(st.name, w[0].as_str().unwrap());
        assert_eq!(st.action.as_deref(), Some(st.name.as_str()));
        assert_eq!([st.frame_start, st.frame_end, st.scale, st.repeat].to_vec(), f64s(&Value::from(w.as_array().unwrap()[1..].to_vec())));
    }
    let b = &track.strips[1];
    assert_eq!((b.blend_type.as_str(), b.extrapolation.as_str()), ("ADD", "HOLD_FORWARD"));
    assert!(b.use_animated_influence);
    assert_eq!(b.fcurves.len(), 1);
    assert_eq!(s.fcurves[b.fcurves[0]].data_path, "influence");
    assert_eq!(s.keys(b.fcurves[0]).value.to_vec(), [0.2f32, 0.8]);
    assert_eq!(b.f64("frame_end_raw").unwrap(), b.frame_end);

    // The discrete / integer flags of the Switch's curves, and none known where the type is float.
    let sw = s.action(s.anim_of("objects", "Switch", None).unwrap().action.as_deref().unwrap()).unwrap();
    let flags = e["switch_flags"].as_object().unwrap();
    assert_eq!(sw.fcurves.len(), flags.len());
    for &i in &sw.fcurves {
        let fc = &s.fcurves[i];
        let w = &flags[&fc.data_path];
        assert_eq!((fc.discrete, fc.integer), (w[0].as_bool(), w[1].as_bool()), "{}", fc.data_path);
    }
    let q = act.fcurves.iter().map(|&i| &s.fcurves[i]).find(|f| f.data_path.ends_with("rotation_quaternion")).unwrap();
    assert_eq!((q.discrete, q.integer), (Some(false), Some(false)));
}

/// A scene a stage wrote natively: a driver's `is_simple_expression` is `null` (unknown) or absent.
#[test]
fn driver_simple_expression_unknown() {
    let src = data().join("small");
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("scene_simple_expression_unknown");
    std::fs::create_dir_all(&dir).unwrap();
    for f in std::fs::read_dir(&src).unwrap() {
        let f = f.unwrap().path();
        if f.is_file() {
            std::fs::copy(&f, dir.join(f.file_name().unwrap())).unwrap();
        }
    }
    let text = std::fs::read_to_string(src.join("scene.json")).unwrap();
    let text = text
        .replace("\"is_simple_expression\": true,", "\"is_simple_expression\": null,")
        .replace("\"is_simple_expression\": false,", "");
    std::fs::write(dir.join("scene.json"), text).unwrap();
    let s = Scene::read(&dir).unwrap();
    let drivers: Vec<_> = s.anim.iter().flat_map(|a| &a.drivers).collect();
    assert_eq!(drivers.len(), 2);
    assert!(drivers.iter().all(|d| d.is_simple_expression.is_none()));
    let orig = Scene::read(&src).unwrap();
    let mut known: Vec<_> = orig.anim.iter().flat_map(|a| &a.drivers).map(|d| d.is_simple_expression).collect();
    known.sort();
    assert_eq!(known, [Some(false), Some(true)]);
}

/// Counts of the bench's scene file against the bench's inventory (`~/mk-scratch/native/ref/inventory_bench13.json`),
/// keys counted as the inventory counts them (by each user of an action).
#[test]
#[ignore]
fn bench13() {
    let home = PathBuf::from(std::env::var("HOME").unwrap()).join("mk-scratch/native");
    let t = std::time::Instant::now();
    let s = Scene::read(home.join("scenes/bench13")).unwrap();
    println!("Scene::read: {:.3} s", t.elapsed().as_secs_f64());
    let inv: Value = serde_json::from_slice(&std::fs::read(home.join("ref/inventory_bench13.json")).unwrap()).unwrap();
    let counts = |key: &str| -> BTreeMap<String, u64> {
        inv[key].as_object().unwrap().iter().map(|(k, v)| (k.clone(), v.as_u64().unwrap())).collect()
    };
    fn add(m: &mut BTreeMap<String, u64>, k: String, n: u64) {
        *m.entry(k).or_default() += n;
    }

    let sc = &inv["scene"];
    assert_eq!(s.objects.len() as u64, sc["objects"].as_u64().unwrap());
    assert_eq!(s.actions.len() as u64, sc["actions"].as_u64().unwrap());
    assert_eq!(s.armatures.len() as u64, sc["armatures"].as_u64().unwrap());
    assert_eq!(s.meshes.len() as u64, sc["meshes"].as_u64().unwrap());
    assert_eq!(s.curves.len() as u64, sc["curves"].as_u64().unwrap());
    assert_eq!(s.cameras.len() as u64, sc["cameras"].as_u64().unwrap());
    assert_eq!(s.shape_keys.len() as u64, sc["shape_keys"].as_u64().unwrap());
    assert_eq!((s.scene.frame_start, s.scene.frame_end), (1, 3101));
    assert_eq!(s.scene.fps as u64, sc["fps"].as_u64().unwrap());

    let mut objects = BTreeMap::new();
    let mut parents = BTreeMap::new();
    let mut ocons = BTreeMap::new();
    let mut bcons = BTreeMap::new();
    let mut mods = BTreeMap::new();
    let mut rot = BTreeMap::new();
    let mut bones = 0u64;
    let mut ik_limits = BTreeMap::new();
    let con_key = |c: &mkr_rig::scene::Constraint| format!("{}{}", c.kind, if c.mute { ":muted" } else { "" });
    for o in &s.objects {
        let mut k = o.kind.clone();
        if o.kind == "EMPTY" {
            k += &format!(":{}", o.str("empty_display_type").unwrap());
        }
        add(&mut objects, k, 1);
        let p = match &o.parent {
            Some(p) => format!("{}:{}", o.parent_type, s.object(p).unwrap().kind),
            None => "none".into(),
        };
        add(&mut parents, p, 1);
        add(&mut rot, format!("object:{}", o.rotation_mode), 1);
        for c in &o.constraints {
            add(&mut ocons, con_key(c), 1);
        }
        for m in &o.modifiers {
            add(&mut mods, format!("{}:{}{}", o.kind, m.kind, if m.bool("show_viewport").unwrap() { "" } else { ":off" }), 1);
        }
        if let Some(pose) = &o.pose {
            bones += pose.bones.len() as u64;
            assert_eq!(pose.bones.len(), s.armature(o.data.as_deref().unwrap()).unwrap().bones.len());
            for b in &pose.bones {
                add(&mut rot, format!("bone:{}", b.rotation_mode), 1);
                for c in &b.constraints {
                    add(&mut bcons, con_key(c), 1);
                }
                let l = b.lock_ik().map(u8::from);
                let u = b.use_ik_limit().map(u8::from);
                let stiff = (b.ik_stiffness().iter().sum::<f64>() * 1000.0).round() != 0.0;
                let stretch = (b.ik_stretch * 1000.0).round() != 0.0;
                if l.iter().chain(&u).any(|&x| x != 0) || stiff || stretch {
                    let k = format!(
                        "lock={}{}{} limit={}{}{} stiff={} stretch={}",
                        l[0], l[1], l[2], u[0], u[1], u[2], stiff as u8, stretch as u8
                    );
                    add(&mut ik_limits, k, 1);
                }
            }
        }
    }
    assert_eq!(objects, counts("objects"));
    assert_eq!(parents, counts("parent_types"));
    assert_eq!(ocons, counts("object_constraints"));
    assert_eq!(bcons, counts("bone_constraints"));
    assert_eq!(mods, counts("modifiers"));
    assert_eq!(rot, counts("rot_modes"));
    assert_eq!(ik_limits, counts("ik_limits"));
    assert_eq!(bones, inv["misc"]["bones"].as_u64().unwrap());
    assert_eq!(s.armatures.iter().map(|a| a.bones.len() as u64).sum::<u64>(), bones);

    // Keys by interpolation and extrapolation, drivers by type: per user, as the inventory walks them.
    let mut interp = BTreeMap::new();
    let mut extrap = BTreeMap::new();
    let mut drivers = BTreeMap::new();
    let mut total = 0u64;
    let mut walk = |ad: Option<&mkr_rig::scene::AnimData>, tag: &str| {
        let Some(ad) = ad else { return };
        let mut actions: Vec<&str> = ad.action.iter().map(String::as_str).collect();
        for t in &ad.nla_tracks {
            actions.extend(t.strips.iter().filter_map(|st| st.action.as_deref()));
        }
        for a in actions {
            for &i in &s.action(a).unwrap().fcurves {
                add(&mut extrap, s.fcurves[i].extrapolation.clone(), 1);
                let k = s.keys(i);
                total += k.len() as u64;
                for &c in k.interp {
                    let name = format!("{:?}", Interp::from_code(c).unwrap()).to_uppercase();
                    add(&mut interp, name, 1);
                }
            }
        }
        for d in &ad.drivers {
            add(&mut drivers, format!("{tag}:{}", d.kind), 1);
        }
    };
    let data_collection = |kind: &str| match kind {
        "MESH" => Some("meshes"),
        "CURVE" | "SURFACE" | "FONT" => Some("curves"),
        "CAMERA" => Some("cameras"),
        "ARMATURE" => Some("armatures"),
        "LIGHT" => Some("lights"),
        _ => None,
    };
    for o in &s.objects {
        walk(s.anim_of("objects", &o.name, None), "object");
        if let (Some(data), Some(coll)) = (&o.data, data_collection(&o.kind)) {
            walk(s.anim_of(coll, data, None), "data");
        }
        if o.kind == "MESH" {
            if let Some(k) = s.shape_keys_of(o).unwrap() {
                walk(s.anim_of("shape_keys", &k.name, None), "shapekeys");
            }
        }
    }
    for ad in &s.anim {
        match (ad.owner.collection.as_str(), ad.owner.embedded.as_deref()) {
            ("worlds", None) => walk(Some(ad), "world"),
            ("materials", None) => walk(Some(ad), "material"),
            ("materials", Some(_)) => walk(Some(ad), "material_nodes"),
            ("node_groups", None) => walk(Some(ad), "node_group"),
            ("scenes", None) if ad.owner.name == s.scene.name => walk(Some(ad), "scene"),
            _ => {}
        }
    }
    assert_eq!(interp, counts("fcurve_interp"));
    assert_eq!(extrap, counts("fcurve_extrap"));
    assert_eq!(drivers, counts("drivers"));
    assert_eq!(total, inv["misc"]["keyframes"].as_u64().unwrap());
    println!(
        "{} objects, {} bones, {} F-curves, {} keys ({} with handles), {} animation data",
        s.objects.len(),
        bones,
        s.fcurves.len(),
        s.keys.frame.len(),
        s.keys.ext_f32.len(),
        s.anim.len()
    );
}
