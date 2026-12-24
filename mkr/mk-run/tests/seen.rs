//! A change is seen: a small project with every kind of file a build reads is built, one thing of it changed, and built again.
//! What stands then is what the changed project makes from nothing; changed back, what the first build made.

use mk_model::pmx::{Bone, Kind, Material, Model, Tail, Vertices};
use mkr_rig::scenediff::{self, Options, Side};
use mk_run::{Asked, build};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const TABLES: &str = r##"
[project]
name = "seen"
fps = 12
frame0 = 13
duration = 1.0
blend = "build/film.blend"

[[output]]
name = "tall"
size = [90, 160]

[look]
palette = "rose-pine-dawn"

[scene]
settle_frames = 2

[[prop]]
name = "sheet"
card = "shapes/sheet.shape"
slots = { image = "photos/a.png" }

[[prop]]
name = "cup"
card = "cards/cup.json"
at = [1.0, 0.0, 0.0]

[[prop]]
name = "model"
card = "stool"
at = [2.0, 0.0, 0.0]

[[prop]]
name = "sign"
card = "cards/sign.gltf"
at = [3.0, 0.0, 0.0]

[[cast]]
name = "her"
pmx = "models/her.pmx"

[[motion.her]]
vmd = "step"

[[light]]
name = "sun"
kind = "sun"
at = [0.0, 0.0, 3.0]
look = [0.0, 0.0, 0.0]
power = 2.0

[[text]]
name = "word"
text = "ab"
font = "plain"
size = 0.1
color = "text"
at = [0.0, 0.0, 1.0]
facing = [0, -1, 0]

[[key]]
target = "cup"
prop = "location"
index = 2
keys = [[0.0, 0.0], [0.5, 0.25]]

[[key]]
target = "sheet"
prop = "location"
index = 2
keys = [[0.0, 0.0], [0.5, 0.15]]

[[shot]]
name = "one"
from = 0.0
to = 1.0
at = [0.0, -4.0, 1.0]
look = [0.0, 0.0, 0.5]
lens = 35.0

[[shot]]
name = "beside"
plate = true
from = 0.0
to = 0.5
at = [1.0, -4.0, 1.0]
look = [0.0, 0.0, 0.5]
lens = 50.0

[[fx]]
kind = "stack"
from = 0.0
to = 0.25
objects = ["cup*"]
shot = "beside"
at = [0.5, 0.5]
height = 0.5
"##;

const SHEET: &str = r#""""A sheet with a picture."""
import side

K = kit.Kit(kit.name, kit.root, slots)
image = kit.load_image(str(K.slots.get("image")))
paper = kit.materials.cafe_deco.paper_mat(K, image)
bm = geo.Poly()
v = [bm.vert(p) for p in ((0, 0, 0), (side.WIDTH, 0, 0), (side.WIDTH, 0, 0.3), (0, 0, 0.3))]
bm.face(v, 0, True, uv=[(0, 0), (1, 0), (1, 1), (0, 1)])
K.to_obj("print", bm, [paper])
"#;

const SIDE: &str = r#""""How wide it is."""
WIDTH = 0.3
"#;

/// A triangle as a glTF file, its places in a file of their own.
const SIGN: &str = r#"{
    "asset": {"version": "2.0"}, "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
    "accessors": [{"bufferView": 0, "componentType": 5126, "type": "VEC3", "count": 3}],
    "bufferViews": [{"buffer": 0, "byteLength": 36}], "buffers": [{"uri": "sign.bin", "byteLength": 36}]
}"#;

fn sign(high: f32) -> Vec<u8> {
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, high, 0.0].iter().flat_map(|v: &f32| v.to_le_bytes()).collect()
}

/// A triangle of one bone that shows `texture`.
fn model(bone: &str) -> Vec<u8> {
    let m = Model {
        vertices: Vertices {
            pos: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            normal: vec![[0.0, 0.0, -1.0]; 3],
            uv: vec![[0.0; 2]; 3],
            kind: vec![Kind::Bdef1; 3],
            bones: vec![[0, -1, -1, -1]; 3],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
            edge_scale: vec![1.0; 3],
            ..Vertices::default()
        },
        faces: vec![0, 1, 2],
        textures: vec!["tex/skin.png".into()],
        materials: vec![Material { name: "skin".into(), index_count: 3, texture: 0, ..Material::default() }],
        bones: vec![Bone { name: bone.into(), tail: Tail::Offset([0.0, 1.0, 0.0]), ..Bone::default() }],
        ..Model::default()
    };
    mk_model::pmx::to_bytes(&m).unwrap()
}

/// A motion of two keys of the bone `step` (Shift-JIS).
fn motion(x: f32) -> Vec<u8> {
    let mut b = b"Vocaloid Motion Data 0002".to_vec();
    b.resize(50, 0);
    b.extend(2u32.to_le_bytes());
    for (frame, x) in [(0u32, 0.0), (10, x)] {
        let mut name = b"step".to_vec();
        name.resize(15, 0);
        b.extend(name);
        b.extend(frame.to_le_bytes());
        [x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0f32].iter().for_each(|v| b.extend(v.to_le_bytes()));
        b.extend([20u8; 64]);
    }
    b.extend([0; 16]);
    b
}

/// A picture of one colour.
fn picture(size: u32) -> Vec<u8> {
    // an uncompressed one, so that a test need no encoder: 24-bit BMP under whatever name
    let row = (size * 3).next_multiple_of(4);
    let mut b = b"BM".to_vec();
    [54 + row * size, 0, 54, 40, size, size, 1 | 24 << 16, 0, row * size, 2835, 2835, 0, 0].iter().for_each(|v| b.extend(v.to_le_bytes()));
    b.resize((54 + row * size) as usize, 90);
    b
}

struct Film(PathBuf);

impl Drop for Film {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

type Made = BTreeMap<PathBuf, Vec<u8>>;

impl Film {
    fn new() -> Film {
        let f = Film(std::env::temp_dir().join(format!("mk-seen-{}", std::process::id())));
        let font = fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../mk-base/data/label.ttf")).unwrap();
        f.put("mk.toml", TABLES);
        f.put("shapes/sheet.shape", SHEET);
        f.put("shapes/side.shape", SIDE);
        f.put("photos/a.png", picture(4));
        f.put("cards/cup.json", r#"{"builder": "library:cafe_saucer"}"#);
        f.put("cards/sign.gltf", SIGN);
        f.put("cards/sign.bin", sign(1.0));
        f.put("models/her.pmx", model("step"));
        f.put("models/tex/skin.png", picture(4));
        f.put("assets/stool/stool.pmx", model("step"));
        f.put("assets/walk.vmd", motion(1.0));
        f.put("assets/plain.ttf", font);
        f.registry("walk.vmd");
        f
    }

    fn path(&self, p: &str) -> PathBuf {
        self.0.join(p)
    }

    fn put(&self, p: &str, text: impl AsRef<[u8]>) {
        let p = self.path(p);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, text).unwrap();
    }

    fn registry(&self, walk: &str) {
        let entry = |slug: &str, kind: &str, path: &str| serde_json::json!({"slug": slug, "kind": kind, "path": self.path(&format!("assets/{path}"))});
        let all = serde_json::json!([entry("stool", "prop", "stool"), entry("step", "motion", walk), entry("plain", "font", "plain.ttf")]);
        self.put("assets/registry.json", all.to_string());
    }

    fn build(&self) -> Value {
        let project = mk_base::project::Project::load(&self.0).unwrap();
        let r = build(Arc::new(project), &Asked { assets: self.path("assets"), ..Asked::default() }).unwrap();
        assert!(r["failed"].is_null(), "{}", r["failed"]);
        r
    }

    fn made(&self) -> Made {
        fn walk(d: &Path, out: &mut Made) {
            for e in fs::read_dir(d).unwrap().map(|e| e.unwrap().path()) {
                if e.is_dir() { walk(&e, out) } else { out.insert(e.clone(), fs::read(&e).unwrap()); }
            }
        }
        let mut out = Made::new();
        ["build/film.scene", "build/film.bake"].iter().for_each(|d| walk(&self.path(d), &mut out));
        out
    }

    /// What the project makes with nothing kept, at the same place.
    fn from_nothing(&self) -> Made {
        let dirs = ["build", ".mk"];
        dirs.iter().for_each(|d| fs::rename(self.path(d), self.path(&format!("{d}.kept"))).unwrap());
        self.build();
        let made = self.made();
        for d in dirs {
            fs::remove_dir_all(self.path(d)).unwrap();
            fs::rename(self.path(&format!("{d}.kept")), self.path(d)).unwrap();
        }
        made
    }
}

impl Film {
    /// What was made on the last build holds what a build from nothing makes: the scene in all it holds, the bake in all
    /// it names (the rows it no longer does stay in the file, marked as nobody's). The search's by-product `clip.reach.npz`
    /// stays the last whole build's; nothing reads it.
    fn as_a_whole_build(&self, what: &str) {
        let dirs = ["build", ".mk"];
        dirs.iter().for_each(|d| fs::rename(self.path(d), self.path(&format!("{d}.short"))).unwrap());
        self.build();
        let [a, b] = ["build", "build.short"].map(|d| Side::read(self.path(d).join("film.scene"), &[]).unwrap());
        let scenes = scenediff::diff(&a, &b, &Options { tol: 0.0, ..Options::default() }).unwrap();
        assert!(scenes.same(), "{what}: another scene than a whole build's: {}", scenes.diffs[0].line);
        let report = mk_tools::bakediff::diff(&self.path("build/film.bake"), &self.path("build.short/film.bake"), &["0".into()]).unwrap().json();
        for e in report["arrays"].as_array().unwrap().iter().filter(|e| e["key"] != "clip.reach.npz") {
            assert!(["equal", "marks"].contains(&e["status"].as_str().unwrap()), "{what}: another bake than a whole build's: {e}");
        }
        for d in dirs {
            fs::remove_dir_all(self.path(d)).unwrap();
            fs::rename(self.path(&format!("{d}.short")), self.path(d)).unwrap();
        }
    }
}

fn same(a: &Made, b: &Made) -> Result<(), String> {
    let names = |m: &Made| m.keys().cloned().collect::<Vec<_>>();
    if names(a) != names(b) {
        return Err("other files".into());
    }
    match a.iter().find(|(p, t)| b[*p] != **t) {
        Some((p, _)) => Err(p.display().to_string()),
        None => Ok(()),
    }
}

#[test]
fn every_change_is_seen() {
    let film = Film::new();
    film.build();
    let first = film.made();
    assert!(film.build()["unchanged"].is_object(), "nothing changed, and it was built again");
    // a file written again: the same bytes are the same film, others of the same length are not
    let write = |p: &str, b: &[u8]| {
        film.put(p, b);
        let later = std::time::SystemTime::now() + std::time::Duration::from_secs(2);
        fs::File::options().write(true).open(film.path(p)).unwrap().set_modified(later).unwrap();
    };
    write("assets/walk.vmd", &motion(1.0));
    assert!(film.build()["unchanged"].is_object(), "a motion written again with the same in it was built again");
    write("assets/walk.vmd", &motion(1.5));
    assert!(film.build()["unchanged"].is_null(), "another motion of the same length was not seen");
    film.put("assets/walk.vmd", motion(1.0));
    film.build();
    let toml = fs::read_to_string(film.path("mk.toml")).unwrap();
    film.put("mk.toml", toml.replace("lens = 35.0", "lens = 45.0"));
    assert!(film.build()["cameras"].is_object(), "another lens, and all of it was built again");
    film.as_a_whole_build("a lens");
    film.put("mk.toml", toml.as_str());
    film.build();
    for (z, what) in [("0.35", "a prop's key"), ("0.15", "a prop's key changed back")] {
        film.put("mk.toml", toml.replace("[0.5, 0.15]", &format!("[0.5, {z}]")));
        let report = film.build();
        assert!(report["keys"].is_object(), "{what}, and all of it was built again: {}", report["log"]);
        film.as_a_whole_build(what);
    }
    film.put("mk.toml", toml.as_str());
    ["build", ".mk"].iter().for_each(|d| fs::remove_dir_all(film.path(d)).unwrap());
    film.build();
    film.put("mk.toml", TABLES.replace("height = 0.5\n", "height = 0.6\n"));
    assert!(film.build()["unchanged"].is_object(), "an effect's own look asked for a build");
    film.put("mk.toml", TABLES);

    type Change<'a> = (&'a str, &'a str, Option<Vec<u8>>);
    let table = |a: &str, b: &str| {
        assert!(TABLES.contains(a), "{a}");
        Some(TABLES.replacen(a, b, 1).into_bytes())
    };
    let slug: Vec<u8> = {
        film.registry("run.vmd");
        fs::read(film.path("assets/registry.json")).unwrap()
    };
    film.registry("walk.vmd");
    film.put("assets/run.vmd", motion(2.0));
    let changes: [Change; 25] = [
        ("the project", "mk.toml", table("duration = 1.0", "duration = 1.5")),
        ("an output", "mk.toml", table("[90, 160]", "[100, 160]")),
        ("the scene", "mk.toml", table("settle_frames = 2", "settle_frames = 3")),
        ("a prop", "mk.toml", table("at = [1.0,", "at = [1.1,")),
        ("a cast member", "mk.toml", table("pmx = \"models/her.pmx\"", "pmx = \"models/her.pmx\"\nat = [0.0, 1.0, 0.0]")),
        ("a motion's table", "mk.toml", table("vmd = \"step\"", "vmd = \"step\"\nscale = 2.0")),
        ("a light", "mk.toml", table("power = 2.0", "power = 3.0")),
        ("a text", "mk.toml", table("text = \"ab\"", "text = \"ac\"")),
        ("a key of what an effect follows", "mk.toml", table("[0.5, 0.25]", "[0.5, 0.35]")),
        ("the frames an effect takes of a plate", "mk.toml", table("to = 0.25", "to = 0.75")),
        ("whether an effect takes any", "mk.toml", table("shot = \"beside\"", "")),
        ("a shape", "shapes/sheet.shape", Some(SHEET.replace("\"print\"", "\"printed\"").into_bytes())),
        ("a file a shape imports", "shapes/side.shape", Some(SIDE.replace("0.3", "0.4").into_bytes())),
        ("a picture a shape loads", "photos/a.png", Some(picture(8))),
        ("a card", "cards/cup.json", Some(br#"{"builder": "library:cafe_mug"}"#.to_vec())),
        ("a glTF file", "cards/sign.gltf", Some(SIGN.replace("{\"mesh\": 0}", "{\"mesh\": 0, \"scale\": [1, 2, 1]}").into_bytes())),
        ("the places beside a glTF file", "cards/sign.bin", Some(sign(2.0))),
        ("her model", "models/her.pmx", Some({
            let mut m = model("step");
            m.extend([0; 4]);
            m
        })),
        ("a texture", "models/tex/skin.png", Some(picture(8))),
        ("a texture taken away", "models/tex/skin.png", None),
        ("a texture that was not there", "assets/stool/tex/skin.png", Some(picture(4))),
        ("a second model in a prop's folder", "assets/stool/tex/skin.bmp", Some(picture(4))),
        ("a motion named by its slug", "assets/walk.vmd", Some(motion(3.0))),
        ("what a slug means", "assets/registry.json", Some(slug)),
        ("a font named by its slug", "assets/plain.ttf", Some({
            let mut f = fs::read(film.path("assets/plain.ttf")).unwrap();
            f.push(0);
            f
        })),
    ];
    // alone, and in one go with what the last build's scene could be brought up to: a lens, a look
    let lens = |t: &str| t.replace("lens = 35.0", "lens = 45.0");
    let look = |t: &str| t.replace("lens = 35.0", "lens = 35.0\nstyle = \"vector\"");
    let beside: [(&str, &dyn Fn(&str) -> String); 3] = [("", &|t| t.to_owned()), (" beside a lens", &lens), (" beside a look", &look)];
    for (what, path, new) in changes {
        // a file is seen by itself: what it changes in one go with is told by the tables
        for (too, also) in &beside[..if path == "mk.toml" { 3 } else { 1 }] {
            let at = film.path(path);
            let was = fs::read(&at).ok();
            match &new {
                Some(b) => film.put(path, b),
                None => fs::remove_file(&at).unwrap(),
            }
            film.put("mk.toml", also(&fs::read_to_string(film.path("mk.toml")).unwrap()));
            film.build();
            same(&film.made(), &film.from_nothing()).unwrap_or_else(|p| panic!("{what} changed{too}: not what is made from nothing: {p}"));
            match was {
                Some(b) => film.put(path, b),
                None => fs::remove_file(&at).unwrap(),
            }
            film.put("mk.toml", TABLES);
            film.build();
            same(&film.made(), &first).unwrap_or_else(|p| panic!("{what} changed back{too}: not the first build: {p}"));
        }
    }
}
