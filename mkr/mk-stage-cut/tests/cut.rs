//! What no recorded film shows: a look that changes inside the clip, a keyed focus, a palette that breathes.

use mk_ctx::{Ctx, Options};
use mk_scene::part::{Lit, Part, PartMeta};
use mk_scene::{Attribute, AttributeData, Data, Domain, Fragment, KeyOptions, MaterialSlot, Mesh, MeshData, Object, Scene, Val};
use mk_stage_cut::{breathe, camera, lights, recamera, scene, shots};
use serde_json::{Value, json};
use std::sync::Arc;

/// A project of its own folder.
fn film(name: &str, tables: &str) -> Ctx {
    let dir = std::env::temp_dir().join(format!("mk-stage-cut-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let head = "[project]\nname = \"t\"\nfps = 30\nframe0 = 11\nduration = 2.0\n[scene]\nstart = 1\n[[output]]\nname = \"main\"\nsize = [320, 180]\n";
    std::fs::write(dir.join("mk.toml"), format!("{head}{tables}")).unwrap();
    let project = mk_base::project::Project::load(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let mut ctx = Ctx::new(Arc::new(project), Options::default()).unwrap();
    scene::run(&mut ctx).unwrap();
    ctx
}

fn view(sc: &Scene, k: &str) -> Val {
    sc.info().view_settings.0.get(k).unwrap().clone()
}

#[test]
fn a_look_span_holds_on_its_frames_alone() {
    let mut ctx = film("span", "[look]\nexposure = 0.5\n[[look.span]]\nfrom = 0.5\nto = 1.0\nexposure = -1.0\n[[look.span]]\nfrom = 1.0\nto = 1.5\ncontrast = \"Punchy\"\n");
    lights::run(&mut ctx).unwrap();
    assert_eq!(view(&ctx.sc, "exposure").as_f64(), Some(0.5));
    assert_eq!(view(&ctx.sc, "look").as_str(), Some("None"));
    let Some(Val::Str(kept)) = ctx.sc.info().custom.0.get("mk_look_spans") else { panic!("the spans are kept") };
    let kept: Value = serde_json::from_str(kept).unwrap();
    assert_eq!(kept["base"], json!({"look": "None", "exposure": 0.5, "gamma": 1.0}));
    assert_eq!(kept["spans"], json!([
        {"frames": [26, 40], "look": "None", "exposure": -1.0, "gamma": 1.0},
        {"frames": [41, 55], "look": "AgX - Punchy", "exposure": 0.5, "gamma": 1.0},
    ]));
}

#[test]
fn an_unknown_contrast_is_refused_with_the_names_there_are() {
    let mut ctx = film("contrast", "[look]\ncontrast = \"Loud\"\n");
    let e = lights::run(&mut ctx).unwrap_err().to_string();
    assert!(e.contains("'Loud'") && e.contains("AgX - Punchy"), "{e}");
}

#[test]
fn a_camera_made_again_from_what_was_kept_is_the_same_camera() {
    let mut ctx = film(
        "focus",
        "[[shot]]\nname = \"a\"\nfrom = 0.0\nto = 1.0\nat = [0.0, -4.0, 1.0]\nlook = [0.0, 0.0, 1.0]\nshake = 1.0\nstyle = \"vector\"\ndof = { focus = \"box\", offset = 0.5 }\n\
         [[shot]]\nname = \"b\"\nfrom = 1.0\nto = 2.0\nat = [0.0, -2.0, 1.0]\nlook = { prop = \"box\", point = [0.0, 0.0, 1.0] }\nstyle = \"vector\"\n\
         [[vector.materials]]\nmatch = [\"paint*\"]\ntone = \"fill\"\n",
    );
    let root = ctx.sc.make_empty("box", None, None).unwrap();
    let card = json!({"use": {"look": [{"name": "", "point": [0.0, 0.0, 1.0]}]}});
    ctx.props.insert("box", mk_ctx::Prop::new("box", root, card.as_object().unwrap().clone()));
    let report = shots::run(&mut ctx).unwrap();
    assert_eq!(report["a"]["frames"], json!([11, 41]));
    let Some(Data::Camera(c)) = ctx.sc.data(ctx.sc.get("a@main").unwrap()) else { panic!("a camera") };
    let away = ctx.sc.curve(c, "dof.focus_distance", 0, &[20.0]).unwrap().unwrap()[0];
    assert!((away - 3.5).abs() < 1e-6, "{away}");

    mk_ctx::camera::watch(&mut ctx).unwrap();
    let was = ctx.camera_states.clone();
    let table = |ctx: &Ctx| ctx.sc.info().custom.0.get("mk_shots").and_then(Val::as_str).unwrap().to_owned();
    let looks = table(&ctx);
    let read: Value = serde_json::from_str(&looks).unwrap();
    assert_eq!(read[1]["styles"]["main"]["vector"]["materials"][0]["match"], json!(["paint*"]));
    let kept = ctx.camera_reads.clone().unwrap();
    shots::replay(&mut ctx, &["b".to_owned()], &kept).unwrap();
    mk_ctx::camera::watch(&mut ctx).unwrap();
    assert_eq!(ctx.camera_states, was);
    assert_eq!(table(&ctx), looks);
    shots::relook(&mut ctx).unwrap();
    assert_eq!(table(&ctx), looks);

    // a stage after shots that keys a camera is told by the save's facts
    ctx.sc.key(c, "lens", 0, &[20.0], &[90.0], KeyOptions::default()).unwrap();
    recamera::facts(&mut ctx).unwrap();
    let facts = ctx.camera_facts.as_ref().unwrap();
    assert_eq!((facts.refused.as_slice(), facts.touched.as_slice()), (&[][..], &["a@main".to_owned()][..]));

    let nothing = mk_ctx::CameraReads::default();
    let e = shots::replay(&mut ctx, &["b".to_owned()], &nothing).unwrap_err();
    assert!(e.downcast_ref::<camera::Missing>().is_some(), "{e}");
}

/// A part of one box: its material's colours are its palette's (a ramp, a colour, a vertex colour), as are a material that
/// nothing wears and a node group.
fn boxed(colour: [f64; 4], stop: f64) -> Part {
    let socket = |id: &str, kind: &str, value: Value| json!({"identifier": id, "name": id, "type": kind, "enabled": true, "linked": false, "value": value});
    let node = |name: &str, kind: &str, id: &str, inputs: Vec<Value>, outputs: Vec<Value>, ramp: Value| {
        json!({"name": name, "label": "", "type": kind, "bl_idname": id, "inputs": inputs, "outputs": outputs, "props": {}, "ramp": ramp,
               "image": null, "group": null, "curves": null, "mute": false, "parent": null, "internal_links": []})
    };
    let mut fac = socket("Color", "RGBA", json!([0.0, 0.0, 0.0, 1.0]));
    fac["linked"] = true.into();
    let mut ramped = socket("Color", "RGBA", Value::Null);
    ramped["linked"] = true.into();
    let stops = json!({"interpolation": "LINEAR", "color_mode": "RGB", "hue_interpolation": "NEAR", "stops": [[0.0, [stop, 0.0, 0.0, 1.0]], [1.0, [1.0, 1.0, 1.0, 1.0]]]});
    let mut dyed = socket("Color", "RGBA", Value::Null);
    dyed["linked"] = true.into();
    let mut dye = node("Dye", "VERTEX_COLOR", "ShaderNodeVertexColor", vec![], vec![dyed.clone()], Value::Null);
    dye["props"] = json!({"layer_name": "dye"});
    let tree = json!({
        "nodes": [
            node("Ramp", "VALTORGB", "ShaderNodeValToRGB", vec![socket("Fac", "VALUE", json!(0.25))], vec![ramped], stops),
            node("Glow", "EMISSION", "ShaderNodeEmission", vec![fac, socket("Strength", "VALUE", json!(1.0))], vec![], Value::Null),
            node("Paint", "BSDF_DIFFUSE", "ShaderNodeBsdfDiffuse", vec![socket("Color", "RGBA", json!(colour))], vec![], Value::Null),
            dye,
            node("Coat", "BSDF_DIFFUSE", "ShaderNodeBsdfDiffuse", vec![dyed], vec![], Value::Null),
        ],
        "links": [["Ramp", "Color", "Glow", "Color"], ["Dye", "Color", "Coat", "Color"]],
    });
    let own = |name: &str| json!({"nodes": [node(name, "BSDF_DIFFUSE", "ShaderNodeBsdfDiffuse", vec![socket("Color", "RGBA", json!(colour))], vec![], Value::Null)], "links": []});
    let mut lit = Lit::default();
    lit.materials.insert("spare".into(), json!({"settings": {}, "tree": own("Spare")}));
    lit.groups.insert("tint".into(), json!({"tree": own("Tint")}));
    lit.materials.insert("paint".into(), json!({"settings": {"diffuse_color": [0.8, 0.8, 0.8, 1.0]}, "tree": tree}));
    let mut cube = MeshData::from_faces(vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], &[3], vec![0, 1, 2]).unwrap();
    cube.attributes.push(Attribute { name: "dye".into(), domain: Domain::Point, data: AttributeData::Color(vec![colour.map(|c| c as f32); 3]) });
    let mut plain = Scene::start();
    let ob = plain.make_mesh("box", cube.clone(), &[], [0.0; 3], [0.0; 3], None, None).unwrap();
    let mut object: Object = plain[ob].clone();
    object.material_slots = vec![MaterialSlot { link: "DATA".into(), material: Some("paint".into()) }];
    let mut mesh: Mesh = plain[plain.mesh_of(ob).unwrap()].clone();
    mesh.materials = vec![Some("paint".into())];
    let materials = ["paint", "spare"].map(|n| { let m = plain.make_material(n).unwrap(); plain[m].clone() }).to_vec();
    let scene = Fragment { objects: vec![object], meshes: vec![mesh], materials, node_groups: vec!["tint".into()], ..Fragment::default() };
    let meta = PartMeta { kind: "prop".into(), name: "box".into(), materials_by_name: true, ..PartMeta::default() };
    Part { meta, scene, meshes: vec![("box".into(), Arc::new(cube))], lit: Some(Arc::new(lit)), ..Part::default() }
}

#[test]
fn a_palette_breathes_between_two_makings_of_a_part() {
    let mut ctx = film(
        "breathe",
        "[look]\npalette = \"rose-pine-dawn\"\n[look.breathe]\npalette = \"rose-pine-moon\"\nkeys = [[0.0, 0.0], [1.0, 1.0]]\nlights = { lamp = 2.0 }\n\
         [[light]]\nname = \"lamp\"\ncolor = \"gold\"\npower = 100\n",
    );
    ctx.sc.merge(boxed([0.2, 0.4, 0.6, 1.0], 0.1), None).unwrap();
    lights::run(&mut ctx).unwrap();
    let report = breathe::run(&mut ctx, &|_, _| Ok(Some(boxed([0.2, 0.1, 0.6, 1.0], 0.9)))).unwrap();
    assert_eq!((&report["sockets"], &report["ramps"], &report["lights"]), (&json!(1), &json!(1), &json!(1)));
    assert_eq!(report["attributes"], json!(1));
    assert_eq!(report["fixed"], json!(["node group tint: a node group that differs does not breathe"]));

    let paint = ctx.sc.get::<mk_scene::Material>("paint").unwrap();
    let tree = ctx.sc.lit(paint).unwrap()["tree"].clone();
    let into_glow: Vec<&Value> = tree["links"].as_array().unwrap().iter().filter(|l| l[2] == "Glow").collect();
    assert_eq!(into_glow, [&json!(["Ramp~breathe.Color.out", "Color", "Glow", "Color"])]);
    let twin = tree["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "Ramp~breathe").unwrap();
    assert_eq!((&twin["ramp"]["stops"][0][1][0], &twin["inputs"][0]["value"]), (&json!(0.9), &json!(0.25)));

    let coat = tree["links"].as_array().unwrap().iter().find(|l| l[2] == "Coat").unwrap();
    assert_eq!(coat, &json!(["Dye~breathe.Color.out", "Color", "Coat", "Color"]));
    let read = tree["nodes"].as_array().unwrap().iter().find(|n| n["name"] == "Dye~breathe").unwrap();
    assert_eq!(read["props"]["layer_name"], "dye~breathe");
    let mesh = ctx.sc.geometry(ctx.sc.get("box").unwrap()).unwrap();
    assert_eq!(mesh.attribute("dye~breathe").unwrap().data, AttributeData::Color(vec![[0.2, 0.1, 0.6, 1.0]; 3]));

    // at mix 0 and 1 the strength and the colour are each palette's own, the strength times its factor
    let Some(Data::Light(la)) = ctx.sc.data(ctx.sc.get("lamp").unwrap()) else { panic!("a light") };
    for (frame, power, palette) in [(11, 100.0, "rose-pine-dawn"), (41, 200.0, "rose-pine-moon")] {
        ctx.sc.goto(frame).unwrap();
        assert!((ctx.sc.value(la, "energy", 0).unwrap() - power).abs() < 1e-3);
        let gold = mk_base::palette::get(palette, []).unwrap();
        let gold = mk_base::palette::linear(gold.get("gold").unwrap()).unwrap();
        for (i, c) in gold.iter().enumerate() {
            let got = ctx.sc.value(la, "color", i as i32).unwrap();
            assert!((got - c).abs() < 1e-5, "frame {frame} channel {i}: {got} {c}");
        }
    }
}
