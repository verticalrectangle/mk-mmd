//! Props made elsewhere: a part packed by `mk part` is in another film what it was in its own, and a glTF file stands as its
//! card says, moves, and tells what of it was left out.

use mk_base::project::Project;
use mk_base::zip::{Packed, Zip};
use mk_ctx::{Ctx, Options};
use mk_run::{Asked, build, packed};
use mk_scene::{Object, Request, Scene, Then};
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

struct Film(PathBuf);

impl Drop for Film {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

impl Film {
    fn new(name: &str, frame0: i32, tables: &str) -> Film {
        let f = Film(std::env::temp_dir().join(format!("mk-doors-{name}-{}", std::process::id())));
        let _ = fs::remove_dir_all(&f.0);
        let head = format!(
            "[project]\nname = \"{name}\"\nfps = 12\nframe0 = {frame0}\nduration = 1.0\nblend = \"build/film.blend\"\n\
             [[output]]\nname = \"tall\"\nsize = [90, 160]\n[scene]\nsettle_frames = 2\n\
             [[shot]]\nname = \"a\"\nfrom = 0.0\nto = 1.0\nat = [0.0, -4.0, 1.0]\nlook = [0.0, 0.0, 0.5]\nlens = 35.0\n"
        );
        f.put("mk.toml", head + tables);
        f
    }

    fn put(&self, p: &str, text: impl AsRef<[u8]>) {
        let p = self.0.join(p);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    fn project(&self) -> Arc<Project> {
        Arc::new(Project::load(&self.0).unwrap())
    }

    /// The build's report and the scene it saved.
    fn build(&self) -> (Value, Scene) {
        let r = build(self.project(), &Asked { assets: self.0.join("assets"), ..Asked::default() }).unwrap();
        assert!(r["failed"].is_null(), "{}", r["failed"]);
        (r, Scene::read(self.0.join("build/film.scene")).unwrap())
    }

    fn pack(&self, prop: &str) -> Vec<u8> {
        let ctx = Ctx::new(self.project(), Options { assets: self.0.join("assets"), ..Options::default() }).unwrap();
        packed(&ctx, prop).unwrap()
    }

    fn bake(&self, file: &str) -> Vec<u8> {
        fs::read(self.0.join("build/film.bake").join(file)).unwrap()
    }
}

/// Where an object stands on `frame`.
fn at(sc: &mut Scene, name: &str, frame: f64) -> [f64; 3] {
    let o = sc.find::<Object>(name).unwrap_or_else(|| panic!("no object {name}"));
    let mut ask = Request::new();
    ask.world(o);
    let s = sc.sample(&ask, &[frame], Then::default()).unwrap();
    let m = s.matrix_world(o).unwrap()[0].to_f64();
    [0, 1, 2].map(|i| (m[i][3] * 1e5).round() / 1e5)
}

/// A tray with a picture on it.
const TRAY: &str = r#""""A tray."""
K = kit.Kit(kit.name, kit.root, slots)
paper = kit.materials.cafe_deco.paper_mat(K, kit.load_image(str(K.slots.get("image"))))
bm = geo.Poly()
v = [bm.vert(p) for p in ((0, 0, 0), (0.3, 0, 0), (0.3, 0.2, 0.1), (0, 0.2, 0.1))]
bm.face(v, 0, True, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
K.to_obj("tray", bm, [paper])
"#;

/// A picture of one colour, PNG.
fn png(rgb: [u8; 3]) -> Vec<u8> {
    let mut out = Vec::new();
    let im = image::RgbImage::from_pixel(4, 4, image::Rgb(rgb));
    im.write_to(&mut std::io::Cursor::new(&mut out), image::ImageFormat::Png).unwrap();
    out
}

#[test]
fn a_packed_part_is_the_prop_it_was() {
    let slides = "[[key]]\ntarget = \"tray\"\nprop = \"location\"\nindex = 0\nkeys = [[0.0, 0.0], [1.0, 0.4]]\n";
    let prop = |card: &str, more: &str| format!("[[prop]]\nname = \"tray\"\ncard = \"{card}\"\nat = [0.2, 0.1, 0.0]\n{more}{slides}");
    let made = Film::new("made", 13, &prop("shapes/tray.shape", "slots = { image = \"red.png\" }\n"));
    made.put("shapes/tray.shape", TRAY);
    made.put("red.png", png([200, 30, 30]));
    let (_, mut first) = made.build();
    let part = made.pack("tray");

    let taken = Film::new("taken", 13, &prop("cards/tray.json", ""));
    taken.put("cards/tray.json", r#"{"source": "tray.part", "front": "+X"}"#);
    taken.put("tray.part", &part);
    let (_, mut second) = taken.build();
    for file in ["bake.bin", "lit.bin"] {
        assert!(made.bake(file) == taken.bake(file), "{file} is another than that of the film it was made in");
    }
    for f in [13.0, 19.0, 25.0] {
        assert_eq!(at(&mut first, "tray", f), at(&mut second, "tray", f));
    }
    // its picture came with it
    let lit: Value = serde_json::from_slice(&taken.bake("bake.json")).unwrap();
    let pictures: Vec<&str> = lit["lit"]["images"].as_object().unwrap().values().filter_map(|i| i["file"].as_str()).collect();
    assert_eq!(pictures.len(), 1);
    assert_eq!(taken.bake(pictures[0]), png([200, 30, 30]));

    // two parts whose materials and pictures have one name and are not the same keep both
    made.put("red.png", png([30, 30, 200]));
    let both = Film::new("both", 13, "[[prop]]\nname = \"a\"\ncard = \"a.part\"\n[[prop]]\nname = \"b\"\ncard = \"b.part\"\nat = [1.0, 0.0, 0.0]\n");
    both.put("a.part", &part);
    both.put("b.part", made.pack("tray"));
    both.build();
    let lit: Value = serde_json::from_slice(&both.bake("bake.json")).unwrap();
    assert_eq!((lit["lit"]["images"].as_object().unwrap().len(), lit["lit"]["materials"].as_object().unwrap().len()), (2, 2));

    // one of a form this mk does not know
    let zip = Zip::parse(&part).unwrap();
    let newer = zip.names().map(|n| {
        let mut b = zip.get(n).unwrap().into_owned();
        if n == "part.json" {
            let mut v: Value = serde_json::from_slice(&b).unwrap();
            v["packed"] = 99.into();
            b = v.to_string().into_bytes();
        }
        Packed::new(n, b, true).unwrap()
    });
    taken.put("tray.part", mk_base::zip::write(newer).unwrap());
    let r = build(taken.project(), &Asked { assets: taken.0.join("assets"), ..Asked::default() }).unwrap();
    let said = r["failed"]["error"].as_str().unwrap();
    assert!(said.contains("prop 'tray'") && said.contains("newer than this mk reads"), "{said}");
}

/// A `.glb`: a box 2 m high and wide, 1 m deep, its foot 3 m up and off the middle, and a red vane on it that turns a
/// quarter about the upright and rises 1 m in a second; with a coat, a second animation and a camera, which mk does not take.
fn glb() -> Vec<u8> {
    let mut bin: Vec<u8> = Vec::new();
    let (mut views, mut accessors) = (Vec::new(), Vec::new());
    let mut put = |kind: &str, of: u32, wide: usize, bytes: Vec<u8>, size: usize| {
        views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
        accessors.push(json!({"bufferView": views.len() - 1, "componentType": of, "type": kind, "count": bytes.len() / size / wide}));
        bin.extend(bytes);
        accessors.len() - 1
    };
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (mut places, mut normals, mut sides) = (Vec::new(), Vec::new(), Vec::<u32>::new());
    for (axis, s) in [(0, 1.0f32), (0, -1.0), (1, 1.0), (1, -1.0), (2, 1.0), (2, -1.0)] {
        let first = places.len() as u32 / 3;
        for (a, b) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let mut p = [0.0f32; 3];
            (p[axis], p[(axis + 1) % 3], p[(axis + 2) % 3]) = (s, a * s, b);
            // Y up: x and y 2 m, z 1 m, off the middle and 3 m up
            places.extend([p[0] + 5.0, p[1] + 4.0, p[2] * 0.5]);
            normals.extend(std::array::from_fn::<f32, 3, _>(|k| if k == axis { s } else { 0.0 }));
        }
        sides.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }
    let box_ = [
        put("VEC3", 5126, 3, floats(&places), 4),
        put("VEC3", 5126, 3, floats(&normals), 4),
        put("SCALAR", 5125, 1, sides.iter().flat_map(|i| i.to_le_bytes()).collect(), 4),
    ];
    let vane = put("VEC3", 5126, 3, floats(&[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5]), 4);
    let red = put("VEC4", 5121, 4, [255, 0, 0, 255].repeat(3), 1);
    let (times, turn) = (put("SCALAR", 5126, 1, floats(&[0.0, 1.0]), 4), put("VEC4", 5126, 4, floats(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.5f32.sqrt(), 0.0, 0.5f32.sqrt()]), 4));
    let rise = put("VEC3", 5126, 3, floats(&[5.0, 5.0, 0.0, 5.0, 6.0, 0.0]), 4);
    let swing = json!({"name": "swing", "channels": [
        {"sampler": 0, "target": {"node": 1, "path": "rotation"}}, {"sampler": 1, "target": {"node": 1, "path": "translation"}},
    ], "samplers": [{"input": times, "output": turn}, {"input": times, "output": rise}]});
    let mut idle = swing.clone();
    idle["name"] = "idle".into();
    let doc = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1, 2]}],
        "nodes": [{"name": "body", "mesh": 0}, {"name": "vane", "mesh": 1, "translation": [5.0, 5.0, 0.0]}, {"name": "eye", "camera": 0}],
        "cameras": [{"type": "perspective", "perspective": {"yfov": 1.0, "znear": 0.1}}],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": box_[0], "NORMAL": box_[1]}, "indices": box_[2], "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": vane, "COLOR_0": red}, "material": 1}]},
        ],
        "materials": [
            {"name": "coat", "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.2, 0.3, 1.0], "metallicFactor": 0.25, "roughnessFactor": 0.75},
             "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 1.0}}},
            {"name": "vane", "emissiveFactor": [0.0, 0.5, 0.0], "doubleSided": true},
        ],
        "animations": [swing, idle], "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": bin.len()}],
    });
    let mut text = doc.to_string().into_bytes();
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut out = b"glTF\x02\0\0\0".to_vec();
    out.extend(((28 + text.len() + bin.len()) as u32).to_le_bytes());
    out.extend((text.len() as u32).to_le_bytes());
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    out
}

#[test]
fn a_gltf_file_stands_and_moves_as_its_card_says() {
    // half its size, on the ground, from half a second on
    let film = Film::new("gltf", 13, "[[prop]]\nname = \"box\"\ncard = \"cards/box.json\"\nat = [1.0, 0.0, 0.0]\n");
    film.put("cards/box.json", r#"{"source": "box.glb", "size": [null, null, 1.0], "start": 0.5}"#);
    film.put("box.glb", glb());
    let (r, mut sc) = film.build();
    let said = &r["stages"]["props"]["box"];
    assert_eq!(said["size"], json!([1.0, 0.5, 1.0]));
    let left = said["left_out"].to_string();
    for what in ["KHR_materials_clearcoat", "the animation 'idle'", "node 'eye': its camera"] {
        assert!(left.contains(what), "{what} is not told of in {left}");
    }
    assert_eq!(said["left_out"].as_array().unwrap().len(), 3, "{left}");

    // the body: 5 m to the side of its own middle and 3 m above it, both taken off
    let body = sc.find::<Object>("box_body").unwrap();
    let corners = sc.bounds(body).unwrap();
    let stands = at(&mut sc, "box_body", 13.0);
    let [west, front, foot] = [0, 1, 2].map(|k| corners.iter().map(|p| f64::from(p[k]) + stands[k]).fold(f64::INFINITY, f64::min));
    assert!(foot.abs() < 1e-5 && (west - 0.5).abs() < 1e-5 && (front + 0.25).abs() < 1e-5, "{foot} {west} {front}");

    // the vane stands on the middle of the box's top until half a second, then rises half a metre and turns a quarter
    assert_eq!(at(&mut sc, "box_vane", 13.0), [1.0, 0.0, 1.0]);
    assert_eq!(at(&mut sc, "box_vane", 19.0), [1.0, 0.0, 1.0]);
    assert_eq!(at(&mut sc, "box_vane", 25.0), [1.0, 0.0, 1.25]);
    let vane = sc.find::<Object>("box_vane").unwrap();
    let mut ask = Request::new();
    ask.world(vane);
    let turned = sc.sample(&ask, &[25.0], Then::default()).unwrap().matrix_world(vane).unwrap()[0].to_f64();
    // half of a quarter: its own x lies between the prop's x and y
    assert!((turned[0][0] - 0.5f64.sqrt()).abs() < 1e-3 && (turned[1][0] - 0.5f64.sqrt()).abs() < 1e-3, "{turned:?}");
}

#[test]
fn a_blender_file_is_refused_with_the_way_out() {
    let film = Film::new("blend", 13, "[[prop]]\nname = \"cup\"\ncard = \"cup.json\"\n");
    film.put("cup.json", r#"{"kind": "blend", "source": "cup.blend"}"#);
    film.put("cup.blend", "BLENDER");
    let r = build(film.project(), &Asked { assets: film.0.join("assets"), ..Asked::default() }).unwrap();
    let said = r["failed"]["error"].as_str().unwrap();
    assert!(said.contains("cup.blend") && said.contains("export it from Blender as glTF"), "{said}");
}

/// A card its own keys show from the film's fourth frame on.
const LATE: &str = r#""""A card that comes late."""
K = kit.Kit(kit.name, kit.root, slots)
paper = kit.materials.cafe_deco.paper_mat(K, kit.load_image("red.png"))
bm = geo.Poly()
v = [bm.vert(p) for p in ((0, 0, 0), (0.3, 0, 0), (0.3, 0.2, 0.1), (0, 0.2, 0.1))]
bm.face(v, 0, True, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
card = K.to_obj("card", bm, [paper])
kit.set_fcurve(card, "hide_render", 0, [13, 16], [1, 0], "CONSTANT")
"#;

#[test]
fn a_piece_not_shown_yet_stands_where_the_film_put_it() {
    let film = Film::new("late", 13, "[[prop]]\nname = \"late\"\ncard = \"shapes/late.shape\"\nat = [40.0, 0.0, 0.0]\n");
    film.put("shapes/late.shape", LATE);
    film.put("red.png", png([200, 30, 30]));
    film.build();
    let doc: Value = serde_json::from_slice(&film.bake("bake.json")).unwrap();
    let card = doc["lit"]["meshes"].as_array().unwrap().iter().find(|m| m["name"] == "late_card").unwrap();
    let (from, frames) = (card["matrix"]["offset"].as_u64().unwrap() as usize, card["matrix"]["frames"].as_u64().unwrap() as usize);
    let bin = film.bake("bake.bin");
    // motion blur reads the row beside a shown frame: a hidden one says where the thing is too
    let x: Vec<f32> = (0..frames).map(|k| 4 * (from + 12 * k + 9)).map(|i| f32::from_le_bytes(bin[i..i + 4].try_into().unwrap())).collect();
    assert!(x.iter().all(|x| (x - 40.0).abs() < 1e-4), "it stands at {x:?}");
}
