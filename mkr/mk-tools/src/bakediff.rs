//! `mk bakediff`: whether two bakes (`<name>.bake/` folders) hold the same scene, array by array, by the names the bakes hold.
//!
//! Every array of both folders is found from its bake.json and compared under a key of names, not of offsets (a bake that put
//! its arrays elsewhere in bake.bin or lit.bin is the same bake):
//!
//! | key | where, and its shape |
//! |---|---|
//! | joints/ARMATURE, nodes/MESH | bake.bin `[frames, bones, 12]`, `[1 or frames, 12]` |
//! | shown/MESH, morphs/MESH | bake.bin `[frames]`, `[frames, targets]` |
//! | cameras/CAMERA, camera_clip/CAMERA | bake.bin `[frames, 15]`, `[frames, 2]` |
//! | by_frame/OBJECT/vertices, /triangles | bake.bin, the geometry each frame shows: `[vertices, 6]`, `[triangles, 4]` |
//! | rings/RING, tints/OBJECT.PROP | bake.bin `[frames, 3]`, `[frames]` |
//! | lit.lights/LIGHT, lit.cameras/CAMERA, lit.objects/OBJECT, lit.points/KEY | bake.bin `[.., 22]`, `[.., 8]`, `[.., 12]`, `[.., 3]` |
//! | lit.anim/KIND/OWNER/NODE/IO/SOCKET | bake.bin `[1 or frames, size]` |
//! | lit.meshes/MESH/matrix, shown, morph_values, object_attrs/KEY | bake.bin, by frame |
//! | lit.meshes/MESH/attributes/KEY, triangles, morph_deltas, bend/..., by_frame/KEY | lit.bin |
//! | lit.screen/WORD/... | lit.bin, each frame of a screen type word decoded ([`mkr::screen_geo`]) |
//! | FILE.bin (the LUTs), glb/..., images/FILE, other files | the LUTs' numbers, scene.glb's accessors, the bytes |
//!
//! Rows that differ only on frames where neither bake draws what they move (a hidden thing's rows are unspecified) are their
//! own class, "hidden": counted and printed apart, not a failure. So are a layer point's positions within 1e-3 ("points":
//! positions hundreds of metres out) and an image whose bytes differ but whose pixels are the same. An array held once in one
//! bake and per frame in the other is compared frame by frame; a by-frame geometry on every frame through the geometry each
//! bake shows there. The rest of bake.json is compared as JSON, offsets left out, numbers within the tolerance; `per_frame`'s
//! marks as the arrays they name. MMD's hashed node names (`mmd_bind<hash>`) are numbered in the order they come. The
//! self-check's measurements (`lit.check`) are reported, not gated.
//!
//! The classes that told a bake Blender made from ours (a ribbon's normals, an outline's welded corners, a bend's fitted
//! tables) are not here: they went with Blender, and two bakes of this program that differ there differ.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use memmap2::Mmap;
use mk_base::pyjson::{self, Repr, Style};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::common::{KEPT, ended, items, matches, round, truthy, usage, write};
use crate::site::meshes;

/// JSON differences listed (all are counted).
const JSON_KEEP: usize = 200;
/// bake.json paths ("/"-joined, list items "#") compared as arrays or not at all, not as JSON.
const JSON_SKIP: [&str; 22] = [
    "per_frame", "*/offset", "cameras/#/clip_at", "by_frame/#/geoms", "by_frame/#/frames", "rings/points",
    "nodes/#/frames", "lit/check", "lit/lights/#/frames", "lit/objects/*/frames", "lit/*/anim/#/frames",
    "lit/world/anim/#/frames", "lit/meshes/#/shown", "lit/meshes/#/matrix/frames", "lit/meshes/#/morphs/deltas",
    "lit/meshes/#/morphs/values", "lit/meshes/#/object_attrs/*/frames", "lit/meshes/#/bend", "lit/meshes/#/triangles",
    "lit/meshes/#/by_frame", "lit/screen/meshes/#/shown", "lit/screen/meshes/#/by_frame",
];
const JSON_SKIP_MORE: [&str; 1] = ["lit/screen/meshes/#/matrix/frames"];
const GLB_SKIP: [&str; 7] = [
    "buffers", "bufferViews", "accessors/#/bufferView", "accessors/#/byteOffset", "accessors/#/sparse/*/bufferView",
    "accessors/#/sparse/*/byteOffset", "images/#/bufferView",
];
/// How far apart a layer point's positions may be: hundreds of metres out, f32's last steps are 1e-4.
const POINTS: f64 = 1e-3;
const IMAGE_SAME: &str = "image: same pixels, other encoding";
/// What is no failure.
const PASSED: [&str; 5] = ["equal", "within", "hidden", "points", IMAGE_SAME];

// ----------------------------------------------------------------------------------------------- what a bake holds
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    I8,
    U8,
    I16,
    U16,
    U32,
    F32,
}

impl Kind {
    fn size(self) -> usize {
        match self {
            Kind::I8 | Kind::U8 => 1,
            Kind::I16 | Kind::U16 => 2,
            Kind::U32 | Kind::F32 => 4,
        }
    }

    fn named(name: &str) -> Kind {
        match name {
            "u16" => Kind::U16,
            "u32" => Kind::U32,
            "u8" => Kind::U8,
            _ => Kind::F32,
        }
    }

    fn of_gltf(component: u64) -> Kind {
        match component {
            5120 => Kind::I8,
            5121 => Kind::U8,
            5122 => Kind::I16,
            5123 => Kind::U16,
            5125 => Kind::U32,
            _ => Kind::F32,
        }
    }

    /// The numbers a run of bytes holds.
    fn read(self, b: &[u8], out: &mut Vec<f64>) {
        out.clear();
        macro_rules! each {
            ($t:ty, $n:literal) => {
                out.extend(b.chunks_exact($n).map(|c| {
                    let mut a = [0u8; $n];
                    a.copy_from_slice(c);
                    <$t>::from_le_bytes(a) as f64
                }))
            };
        }
        match self {
            Kind::I8 => out.extend(b.iter().map(|b| *b as i8 as f64)),
            Kind::U8 => out.extend(b.iter().map(|b| *b as f64)),
            Kind::I16 => each!(i16, 2),
            Kind::U16 => each!(u16, 2),
            Kind::U32 => each!(u32, 4),
            Kind::F32 => each!(f32, 4),
        }
    }
}

/// What an axis's index means.
#[derive(Clone, Debug)]
enum Axis {
    Frame,
    /// Bones, shape keys.
    Names(Vec<String>),
    /// A row's values.
    Fields(Vec<String>),
    /// "vertex": "vertex 17".
    Word(&'static str),
}

fn fields(names: &[&str]) -> Axis {
    Axis::Fields(names.iter().map(|n| (*n).to_owned()).collect())
}

/// `m[row][column]`, column by column.
fn affine() -> Vec<String> {
    (0..4).flat_map(|c| (0..3).map(move |r| format!("m[{r}][{c}]"))).collect()
}

const XYZ: [&str; 3] = ["x", "y", "z"];
const LIGHT: [&str; 22] = [
    "x", "y", "z", "forward_x", "forward_y", "forward_z", "right_x", "right_y", "right_z", "up_x", "up_y", "up_z", "r", "g",
    "b", "energy", "size_x", "size_y", "spot_size", "spot_blend", "radius", "shown",
];
const LIT_CAMERA: [&str; 8] =
    ["use_dof", "focus_distance", "fstop", "blades", "rotation", "ratio", "ortho_scale", "sensor_width"];

/// The names of an attribute's values.
fn components(key: &str, n: usize) -> Axis {
    match key {
        "position" | "normal" | "generated" => fields(&XYZ),
        "bend" => fields(&["alpha", "beta"]),
        _ => Axis::Fields((0..n).map(|i| format!("c{i}")).collect()),
    }
}

/// A run of numbers in a file of the bake: rows of `cols`.
#[derive(Clone, Debug)]
struct Run {
    file: String,
    /// Bytes from the file's start.
    offset: usize,
    kind: Kind,
}

#[derive(Clone, Debug)]
struct Arr {
    run: Run,
    shape: Vec<usize>,
    axes: Vec<Axis>,
}

impl Arr {
    fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A part of a geometry: its rows and their values.
struct Part {
    run: Run,
    rows: usize,
    cols: usize,
}

/// What a frame-by-frame object shows on each frame: the geometry (-1: hidden) and each geometry's parts by name.
struct Geoms {
    frames: Vec<i64>,
    geoms: Vec<BTreeMap<String, Part>>,
    fields: BTreeMap<String, Axis>,
    /// Each geometry's runs of material slots, where the record has them.
    slots: Option<Vec<Value>>,
}

/// A bake folder: bake.json, its arrays, and the files that are read through something else.
struct Bake {
    folder: PathBuf,
    doc: Value,
    n: usize,
    frame0: i64,
    arrays: BTreeMap<String, Arr>,
    geoms: BTreeMap<String, Geoms>,
    screen: BTreeSet<String>,
    problems: Vec<String>,
    covers: BTreeSet<String>,
    glb: Option<Value>,
    glb_file: String,
    /// Where the bytes of scene.glb's arrays begin.
    glb_from: usize,
    files: BTreeSet<String>,
    maps: HashMap<String, Mmap>,
}

fn int(v: &Value) -> usize {
    v.as_u64().unwrap_or(0) as usize
}

fn named(v: &Value) -> String {
    v.as_str().map_or_else(|| v.repr(), str::to_owned)
}

fn table(v: &Value) -> impl Iterator<Item = (&String, &Value)> {
    v.as_object().into_iter().flatten()
}

/// bake.json with MMD's hashed node names numbered within each graph (a lit material, group, the world) in the order they
/// first come: the same scene built twice names them otherwise.
fn stable(mut doc: Value) -> Result<Value> {
    const NAME: &str = "mmd_bind";
    let renumber = |rec: &mut Value| -> Result<()> {
        let said = pyjson::dumps(rec, Style::PLAIN)?;
        if !said.contains(NAME) {
            return Ok(());
        }
        let (mut seen, mut out, mut rest): (Vec<&str>, _, _) = (Vec::new(), String::with_capacity(said.len()), said.as_str());
        while let Some(at) = rest.find(NAME) {
            let from = at + NAME.len();
            out.push_str(&rest[..at]);
            let sign = rest[from..].starts_with(['-', '.']) as usize;
            let digits = rest[from + sign..].bytes().take_while(u8::is_ascii_digit).count();
            let end = if digits > 0 { from + sign + digits } else { from };
            if digits > 0 {
                let name = &rest[at..end];
                let i = seen.iter().position(|s| *s == name).unwrap_or_else(|| {
                    seen.push(name);
                    seen.len() - 1
                });
                out.push_str(&format!("{NAME}#{i}"));
            } else {
                out.push_str(NAME);
            }
            rest = &rest[end..];
        }
        out.push_str(rest);
        *rec = pyjson::loads(out.as_bytes())?;
        Ok(())
    };
    if let Some(lit) = doc.get_mut("lit") {
        for key in ["materials", "groups"] {
            for (_, rec) in lit.get_mut(key).and_then(Value::as_object_mut).into_iter().flatten() {
                renumber(rec)?;
            }
        }
        if let Some(w) = lit.get_mut("world").filter(|w| w.is_object()) {
            renumber(w)?;
        }
    }
    Ok(doc)
}

impl Bake {
    fn open(folder: &Path) -> Result<Bake> {
        let doc = stable(pyjson::read(&folder.join("bake.json"))?)?;
        let glb_file = doc["glb"].as_str().filter(|g| !g.is_empty()).unwrap_or("scene.glb").to_owned();
        let mut files = BTreeSet::new();
        let mut maps = HashMap::new();
        for p in crate::common::walk(folder, &|_| true) {
            let rel = p.strip_prefix(folder)?.display().to_string();
            let f = std::fs::File::open(&p)?;
            if f.metadata()?.len() > 0 {
                // SAFETY: a bake's files are written whole beside their place and renamed into it, never changed there.
                maps.insert(rel.clone(), unsafe { Mmap::map(&f) }.with_context(|| p.display().to_string())?);
            }
            files.insert(rel);
        }
        let mut b = Bake {
            folder: folder.to_owned(),
            n: int(&doc["frames"]),
            frame0: doc["frame0"].as_i64().unwrap_or(0),
            doc: Value::Null,
            arrays: BTreeMap::new(),
            geoms: BTreeMap::new(),
            screen: BTreeSet::new(),
            problems: Vec::new(),
            covers: BTreeSet::new(),
            glb: None,
            glb_from: 0,
            glb_file,
            files,
            maps,
        };
        if let Some((js, _)) = b.maps.get(&b.glb_file).and_then(|m| meshes::parts(m)) {
            b.glb = Some(pyjson::loads(js)?);
            b.glb_from = 28 + js.len();
        }
        b.layout(&doc);
        b.doc = doc;
        Ok(b)
    }

    fn bytes(&self, file: &str) -> &[u8] {
        self.maps.get(file).map_or(&[], |m| m)
    }

    /// The bytes of `n` numbers of a run from the `from`th on; `None` when the file ends before them.
    fn part(&self, r: &Run, from: usize, n: usize) -> Option<&[u8]> {
        let s = r.kind.size();
        self.bytes(&r.file).get(r.offset + from * s..r.offset + (from + n) * s)
    }

    fn label(&self, i: usize, axis: &Axis) -> String {
        match axis {
            Axis::Frame => format!("frame {} (k {i})", self.frame0 + i as i64),
            Axis::Names(n) => n.get(i).map_or_else(|| format!("#{i}").repr(), |n| n.repr()),
            Axis::Fields(n) => n.get(i).cloned().unwrap_or_else(|| format!("#{i}")),
            Axis::Word(w) => format!("{w} {i}"),
        }
    }

    // ---------------------------------------------------------------------------------------------- the layout
    fn add(&mut self, key: String, file: &str, offset: usize, kind: Kind, shape: &[usize], axes: Vec<Axis>) {
        if self.geoms.contains_key(&key) || self.arrays.contains_key(&key) {
            self.problems.push(format!("two arrays named {key}"));
        }
        let run = Run { file: file.to_owned(), offset, kind };
        self.arrays.insert(key, Arr { run, shape: shape.to_vec(), axes });
    }

    /// An array of bake.bin, its place counted in numbers.
    fn row(&mut self, key: String, at: &Value, shape: &[usize], axes: Vec<Axis>) {
        self.add(key, "bake.bin", 4 * int(at), Kind::F32, shape, axes);
    }

    /// Rows of bake.bin held once or per frame.
    fn held(&mut self, key: String, rec: &Value, names: Vec<String>) {
        let frames = rec["frames"].as_u64().filter(|f| *f > 0).unwrap_or(1) as usize;
        self.row(key, &rec["offset"], &[frames, names.len()], vec![Axis::Frame, Axis::Fields(names)]);
    }

    /// A row of bake.bin that says on which frames a thing shows; nothing for one that always does.
    fn shown(&mut self, key: String, at: &Value) {
        if at.is_u64() {
            self.row(key, at, &[self.n], vec![Axis::Frame]);
        }
    }

    fn layout(&mut self, d: &Value) {
        let n = self.n;
        let strings = |v: &Value| items(v).iter().map(named).collect::<Vec<String>>();
        let names = |v: &[&str]| v.iter().map(|s| (*s).to_owned()).collect::<Vec<String>>();
        for a in items(&d["armatures"]) {
            let bones = strings(&a["bones"]);
            let (key, shape) = (format!("joints/{}", named(&a["name"])), [n, bones.len(), 12]);
            self.row(key, &a["offset"], &shape, vec![Axis::Frame, Axis::Names(bones), Axis::Fields(affine())]);
        }
        for e in items(&d["nodes"]) {
            self.held(format!("nodes/{}", named(&e["name"])), e, affine());
        }
        for e in items(&d["shown"]) {
            self.shown(format!("shown/{}", named(&e["name"])), &e["offset"]);
        }
        let targets: HashMap<String, Vec<String>> = self.glb.as_ref().map(|g| {
            let of = |node: &Value| {
                let mesh = &g["meshes"][node["mesh"].as_u64()? as usize];
                let t = strings(&mesh["extras"]["targetNames"]);
                (!t.is_empty()).then(|| (named(&node["name"]), t))
            };
            items(&g["nodes"]).iter().filter_map(of).collect()
        }).unwrap_or_default();
        for e in items(&d["morphs"]) {
            let (name, count) = (named(&e["name"]), int(&e["count"]));
            let own = targets.get(&name).filter(|t| t.len() == count);
            let axis = own.map_or(Axis::Word("target"), |t| Axis::Names(t.clone()));
            self.row(format!("morphs/{name}"), &e["offset"], &[n, count], vec![Axis::Frame, axis]);
        }
        for c in items(&d["cameras"]) {
            let name = named(&c["name"]);
            let mut all = affine();
            all.extend(names(&["lens", "shift_x", "shift_y"]));
            self.row(format!("cameras/{name}"), &c["offset"], &[n, 15], vec![Axis::Frame, Axis::Fields(all)]);
            let clip = fields(&["clip_start", "clip_end"]);
            self.row(format!("camera_clip/{name}"), &c["clip_at"], &[n, 2], vec![Axis::Frame, clip]);
        }
        for e in items(&d["by_frame"]) {
            let run = |at: &Value| Run { file: "bake.bin".to_owned(), offset: 4 * int(at), kind: Kind::F32 };
            let geom = |g: &Value| {
                let v = Part { run: run(&g[0]), rows: int(&g[1]), cols: 6 };
                let t = Part { run: run(&g[2]), rows: int(&g[3]), cols: 4 };
                [("vertices".to_owned(), v), ("triangles".to_owned(), t)].into()
            };
            let fields = [
                ("vertices".to_owned(), fields(&["x", "y", "z", "nx", "ny", "nz"])),
                ("triangles".to_owned(), fields(&["v0", "v1", "v2", "slot"])),
            ];
            let frames = items(&e["frames"]).iter().map(|f| f.as_i64().unwrap_or(-1)).collect();
            let g = Geoms { frames, geoms: items(&e["geoms"]).iter().map(geom).collect(), fields: fields.into(), slots: None };
            self.geoms.insert(format!("by_frame/{}", named(&e["name"])), g);
        }
        for (i, at) in table(&d["rings"]["points"]) {
            self.row(format!("rings/{i}"), at, &[n, 3], vec![Axis::Frame, fields(&XYZ)]);
        }
        for t in items(&d["looks"]["tints"]) {
            let key = format!("tints/{}.{}", named(&t["object"]), named(&t["prop"]));
            self.row(key, &t["offset"], &[n], vec![Axis::Frame]);
        }
        let lit = &d["lit"];
        if truthy(lit) {
            self.lit(lit);
        }
        let view = &lit["view"];
        let spans = items(&view["spans"]).iter().map(|s| &s["lut"]);
        for lut in [&d["looks"]["lut"], &view["lut"], &lit["screen"]["lut"]].into_iter().chain(spans) {
            // a LUT two records name: once
            let Some(file) = lut["file"].as_str().filter(|f| !self.arrays.contains_key(*f)) else { continue };
            let m = lut["n"].as_u64().filter(|m| *m > 0).unwrap_or(65) as usize;
            let axes = vec![Axis::Word("b"), Axis::Word("g"), Axis::Word("r"), fields(&["r", "g", "b"])];
            self.add(file.to_owned(), file, 0, Kind::F32, &[m, m, m, 3], axes);
        }
        self.glb_arrays();
    }

    fn lit(&mut self, lit: &Value) {
        let n = self.n;
        let lb = lit["file"].as_str().unwrap_or("lit.bin").to_owned();
        // screen type's tables are read through their decoder
        self.covers.insert(lb.clone());
        for l in items(&lit["lights"]) {
            self.held(format!("lit.lights/{}", named(&l["name"])), l, LIGHT.map(str::to_owned).into());
        }
        for (c, rec) in table(&lit["cameras"]) {
            self.row(format!("lit.cameras/{c}"), &rec["offset"], &[n, 8], vec![Axis::Frame, fields(&LIT_CAMERA)]);
        }
        for (name, m) in table(&lit["objects"]) {
            self.held(format!("lit.objects/{name}"), m, affine());
        }
        let world = &lit["world"];
        let owners = table(&lit["materials"]).map(|(k, v)| ("material", k.clone(), v));
        let owners = owners.chain(table(&lit["groups"]).map(|(k, v)| ("group", k.clone(), v)));
        let own = world.is_object().then(|| ("world", world["name"].as_str().unwrap_or("None").to_owned(), world));
        for (kind, owner, rec) in owners.chain(own) {
            for a in items(&rec["anim"]) {
                let size = a["size"].as_u64().filter(|s| *s > 0).unwrap_or(1);
                let socket = format!("{}/{}/{}", named(&a["node"]), named(&a["io"]), named(&a["socket"]));
                self.held(format!("lit.anim/{kind}/{owner}/{socket}"), a, (0..size).map(|i| format!("[{i}]")).collect());
            }
        }
        for (key, p) in table(&lit["points"]) {
            self.row(format!("lit.points/{key}"), &p["offset"], &[n, 3], vec![Axis::Frame, fields(&XYZ)]);
        }
        for m in items(&lit["meshes"]) {
            self.mesh(m, &lb);
        }
        for m in items(&lit["screen"]["meshes"]) {
            let pre = format!("lit.screen/{}", named(&m["name"]));
            if truthy(&m["matrix"]) {
                self.held(format!("{pre}/matrix"), &m["matrix"], affine());
            }
            self.shown(format!("{pre}/shown"), &m["shown"]);
            self.screen.insert(pre);
        }
    }

    fn mesh(&mut self, m: &Value, lb: &str) {
        let (n, pre, nv) = (self.n, format!("lit.meshes/{}", named(&m["name"])), int(&m["vertices"]));
        if truthy(&m["matrix"]) {
            self.held(format!("{pre}/matrix"), &m["matrix"], affine());
        }
        self.shown(format!("{pre}/shown"), &m["shown"]);
        for (k, a) in table(&m["object_attrs"]) {
            self.held(format!("{pre}/object_attrs/{k}"), a, ["r", "g", "b", "a"].map(str::to_owned).into());
        }
        let kind = |a: &Value| Kind::named(a["type"].as_str().unwrap_or("f32"));
        for (k, a) in table(&m["attributes"]) {
            let c = int(&a["comp"]);
            let axes = vec![Axis::Word("vertex"), components(k, c)];
            self.add(format!("{pre}/attributes/{k}"), lb, int(&a["offset"]), kind(a), &[nv, c], axes);
        }
        let corners = || fields(&["v0", "v1", "v2"]);
        let t = &m["triangles"];
        if truthy(t) {
            let axes = vec![Axis::Word("triangle"), corners()];
            self.add(format!("{pre}/triangles"), lb, int(&t["offset"]), Kind::U32, &[int(&t["count"]), 3], axes);
        }
        let mo = &m["morphs"];
        if truthy(mo) {
            let names: Vec<String> = items(&mo["names"]).iter().map(named).collect();
            let axes = vec![Axis::Names(names.clone()), Axis::Word("vertex"), fields(&XYZ)];
            self.add(format!("{pre}/morph_deltas"), lb, int(&mo["deltas"]), Kind::F32, &[names.len(), nv, 3], axes);
            let shape = [n, names.len()];
            self.row(format!("{pre}/morph_values"), &mo["values"], &shape, vec![Axis::Frame, Axis::Names(names)]);
        }
        let b = &m["bend"];
        if truthy(b) {
            for k in ["center", "ref", "other"] {
                let at = int(&b[k]);
                self.add(format!("{pre}/bend/{k}"), lb, at, Kind::U32, &[int(&b["fans"])], vec![Axis::Word("fan")]);
            }
            for (k, one) in [("corners", "corner"), ("edges", "edge"), ("faces", "face")] {
                let (at, count) = (int(&b[k]["offsets"]), int(&b[k]["count"]) + 1);
                self.add(format!("{pre}/bend/{k}/offsets"), lb, at, Kind::U32, &[count], vec![Axis::Word(one)]);
                let (at, size) = (int(&b[k]["items"]), int(&b[k]["size"]));
                self.add(format!("{pre}/bend/{k}/items"), lb, at, Kind::U32, &[size], vec![Axis::Word("item")]);
            }
        }
        let bf = &m["by_frame"];
        if truthy(bf) {
            let mut names = BTreeMap::from([("triangles".to_owned(), corners())]);
            let run = |at: &Value, kind| Run { file: lb.to_owned(), offset: int(at), kind };
            let geoms = items(&bf["geoms"]).iter().map(|g| {
                let mut parts = BTreeMap::new();
                for (k, a) in table(&g["attributes"]) {
                    let (key, c) = (format!("attributes/{k}"), int(&a["comp"]));
                    names.insert(key.clone(), components(k, c));
                    parts.insert(key, Part { run: run(&a["offset"], kind(a)), rows: int(&g["vertices"]), cols: c });
                }
                let t = &g["triangles"];
                parts.insert("triangles".into(), Part { run: run(&t["offset"], Kind::U32), rows: int(&t["count"]), cols: 3 });
                parts
            });
            let geoms = geoms.collect();
            let slots = items(&bf["geoms"]).iter().map(|g| g["slots"].clone()).collect();
            let frames = items(&bf["frames"]).iter().map(|f| f.as_i64().unwrap_or(-1)).collect();
            self.geoms.insert(format!("{pre}/by_frame"), Geoms { frames, geoms, fields: names, slots: Some(slots) });
        }
    }

    fn glb_arrays(&mut self) {
        let Some(g) = self.glb.take() else { return };
        let mut names: HashMap<u64, String> = HashMap::new();
        let mut name = |a: &Value, key: String| {
            if let Some(a) = a.as_u64() {
                names.entry(a).or_insert(key);
            }
        };
        let called = |v: &Value, i: usize| v["name"].as_str().map_or_else(|| i.to_string(), str::to_owned);
        for (mi, mesh) in items(&g["meshes"]).iter().enumerate() {
            for (pi, p) in items(&mesh["primitives"]).iter().enumerate() {
                let base = format!("glb/mesh {}/{pi}", called(mesh, mi));
                table(&p["attributes"]).for_each(|(k, a)| name(a, format!("{base}/{k}")));
                name(&p["indices"], format!("{base}/indices"));
                for (ti, t) in items(&p["targets"]).iter().enumerate() {
                    table(t).for_each(|(k, a)| name(a, format!("{base}/target {ti}/{k}")));
                }
            }
        }
        for (si, s) in items(&g["skins"]).iter().enumerate() {
            name(&s["inverseBindMatrices"], format!("glb/skin {}/inverse_bind", called(s, si)));
        }
        for (ii, im) in items(&g["images"]).iter().enumerate() {
            if let Some(v) = im["bufferView"].as_u64() {
                let n = int(&g["bufferViews"][v as usize]["byteLength"]);
                let key = format!("glb/image {ii} {}", im["name"].as_str().unwrap_or_default());
                self.glb_view(&g, key, v, 0, Kind::U8, &[n], vec![Axis::Word("byte")]);
            }
        }
        for (i, acc) in items(&g["accessors"]).iter().enumerate() {
            let key = names.get(&(i as u64)).cloned().unwrap_or_else(|| format!("glb/accessor {i}"));
            let kind = |v: &Value| Kind::of_gltf(v["componentType"].as_u64().unwrap_or(5126));
            let c = match acc["type"].as_str() {
                Some("SCALAR") => 1,
                Some("VEC2") => 2,
                Some("VEC3") => 3,
                Some("VEC4" | "MAT2") => 4,
                Some("MAT3") => 9,
                _ => 16,
            };
            let axes = |w: &'static str| vec![Axis::Word(w), components("", c)];
            if let Some(v) = acc["bufferView"].as_u64() {
                let at = int(&acc["byteOffset"]);
                self.glb_view(&g, key.clone(), v, at, kind(acc), &[int(&acc["count"]), c], axes("element"));
            }
            // a sparse one is compared as it is written: which elements, and their values
            let sp = &acc["sparse"];
            if truthy(sp) {
                let (n, ix, vs) = (int(&sp["count"]), &sp["indices"], &sp["values"]);
                let at = |v: &Value| (v["bufferView"].as_u64().unwrap_or(0), int(&v["byteOffset"]));
                let ((a, i), (b, j)) = (at(ix), at(vs));
                self.glb_view(&g, format!("{key}/sparse_indices"), a, i, kind(ix), &[n], vec![Axis::Word("entry")]);
                self.glb_view(&g, format!("{key}/sparse_values"), b, j, kind(acc), &[n, c], axes("entry"));
            }
        }
        self.glb = Some(g);
    }

    #[allow(clippy::too_many_arguments)]
    fn glb_view(&mut self, g: &Value, key: String, view: u64, at: usize, kind: Kind, shape: &[usize], axes: Vec<Axis>) {
        let view = &g["bufferViews"][view as usize];
        let row = kind.size() * shape[1..].iter().product::<usize>();
        if view["byteStride"].as_u64().is_some_and(|s| s != 0 && s as usize != row) {
            self.problems.push(format!("{key}: an interleaved accessor (not compared)"));
            return;
        }
        let (at, file) = (self.glb_from + int(&view["byteOffset"]) + at, self.glb_file.clone());
        self.add(key, &file, at, kind, shape, axes);
    }

    /// `per_frame`'s marks: the array each one's place names, its numbers a row and its scope.
    fn marks(&self) -> BTreeSet<(String, i64, Option<String>)> {
        let mut at: HashMap<usize, &String> = HashMap::new();
        for (k, a) in self.arrays.iter().filter(|(_, a)| a.run.file == "bake.bin" && a.len() > 0) {
            at.entry(a.run.offset / 4).or_insert(k);
        }
        let one = |r: &Value| {
            let name = at.get(&int(&r[0])).map_or_else(|| format!("?{}", r[0]), |k| (*k).clone());
            (name, r[1].as_i64().unwrap_or(0), r.get(2).filter(|s| !s.is_null()).map(named))
        };
        items(&self.doc["per_frame"]).iter().map(one).collect()
    }
}

// --------------------------------------------------------------------------------------------------- comparing
/// The tolerance of an array: the last GLOB=TOL its key matches, else the default.
struct Tol {
    default: f64,
    rules: Vec<(String, f64)>,
}

impl Tol {
    fn new(specs: &[String]) -> Result<Tol> {
        let mut t = Tol { default: 1e-5, rules: Vec::new() };
        for s in specs {
            let number = |v: &str| v.trim().parse::<f64>().map_err(|_| usage(format_args!("--tol {s}: want TOL or GLOB=TOL")));
            match s.rsplit_once('=') {
                Some((glob, v)) => t.rules.push((glob.to_owned(), number(v)?)),
                None => t.default = number(s)?,
            }
        }
        Ok(t)
    }

    fn of(&self, key: &str) -> f64 {
        self.rules.iter().rev().find(|r| matches(key, &r.0)).map_or(self.default, |r| r.1)
    }
}

/// What the comparison says of one array or file.
struct Entry {
    key: String,
    status: String,
    max: Option<f64>,
    more: Map<String, Value>,
}

impl Entry {
    fn new(key: impl Into<String>, status: &str) -> Entry {
        Entry { key: key.into(), status: status.to_owned(), max: None, more: Map::new() }
    }

    fn with(mut self, k: &str, v: impl Into<Value>) -> Entry {
        self.more.insert(k.to_owned(), v.into());
        self
    }

    fn most(mut self, max: f64) -> Entry {
        self.max = Some(max);
        self
    }

    fn json(&self) -> Value {
        let mut m = Map::from_iter([("key".to_owned(), json!(self.key)), ("status".to_owned(), json!(self.status))]);
        if let Some(v) = self.max {
            // JSON has no infinity
            m.insert("max".into(), if v.is_finite() { json!(v) } else { json!("inf") });
        }
        m.extend(self.more.clone());
        m.into()
    }

    fn line(&self) -> String {
        let max = self.max.map(|m| if m.is_finite() { exponent(m) } else { "inf".to_owned() }).unwrap_or_default();
        let mut bits = vec![format!("{:<13}", self.status), format!("{max:>10}"), self.key.clone()];
        let get = |k: &str| self.more.get(k).filter(|v| !v.is_null());
        if let Some(w) = get("where") {
            bits.push(format!("at {}", named(w)));
        }
        if self.more.contains_key("a") || self.more.contains_key("b") {
            let said = |k: &str| self.more.get(k).unwrap_or(&Value::Null).repr();
            bits.push(format!("a={} b={}", said("a"), said("b")));
        }
        bits.extend(["shape_a", "shape_b", "note"].iter().filter_map(|k| Some(format!("{k}={}", named(get(k)?)))));
        if let Some(n) = get("over").and_then(Value::as_u64).filter(|n| *n > 0) {
            bits.push(format!("({n} over)"));
        }
        bits.join("  ")
    }
}

/// A number as `%.3e` writes it.
fn exponent(v: f64) -> String {
    let s = format!("{v:.3e}");
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// The largest difference of two runs of numbers and where it is, and how many differ by more than is allowed.
#[derive(Clone, Copy, Default)]
struct Best {
    max: f64,
    at: usize,
    a: f64,
    b: f64,
    over: usize,
    /// Whether anything was compared.
    any: bool,
}

impl Best {
    /// This and what comes after it.
    fn then(self, n: Best) -> Best {
        let over = self.over + n.over;
        let further = n.any && (!self.any || n.max > self.max);
        Best { over, any: self.any || n.any, ..if further { n } else { self } }
    }
}

/// Not a number equals itself, and is infinitely far from a number.
fn apart(a: f64, b: f64) -> f64 {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => 0.0,
        (false, false) if a == b => 0.0,
        (false, false) => (a - b).abs(),
        _ => f64::INFINITY,
    }
}

/// Compares numbers held as bytes; `None` when one side is too short.
fn compare(a: Option<&[u8]>, ka: Kind, b: Option<&[u8]>, kb: Kind, tol: f64) -> Option<Best> {
    const PIECE: usize = 1 << 14;
    let (a, b) = (a?, b?);
    let n = a.len() / ka.size();
    let piece = |i: usize| {
        let (from, to) = (i * PIECE, n.min((i + 1) * PIECE));
        let (x, y) = (&a[from * ka.size()..to * ka.size()], &b[from * kb.size()..to * kb.size()]);
        if ka == kb && x == y {
            return Best { any: from == 0, ..Best::default() };
        }
        let (mut u, mut v) = (Vec::with_capacity(PIECE), Vec::with_capacity(PIECE));
        ka.read(x, &mut u);
        kb.read(y, &mut v);
        let mut best = Best { any: true, at: from, a: u[0], b: v[0], max: -1.0, over: 0 };
        for (i, (x, y)) in u.iter().zip(&v).enumerate() {
            let d = apart(*x, *y);
            best.over += (d > tol) as usize;
            if d > best.max {
                (best.max, best.at, best.a, best.b) = (d, from + i, *x, *y);
            }
        }
        best
    };
    let pieces = n.div_ceil(PIECE);
    if pieces < 8 {
        return Some((0..pieces).map(piece).fold(Best::default(), Best::then));
    }
    let all: Vec<Best> = (0..pieces).into_par_iter().map(piece).collect();
    Some(all.into_iter().fold(Best::default(), Best::then))
}

fn result(key: &str, best: Best, tol: f64, at: impl FnOnce() -> String, shape: Value, note: Option<String>) -> Entry {
    let status = match best.max {
        m if !best.any || m == 0.0 => "equal",
        m if m <= tol => "within",
        _ => "over",
    };
    let mut e = Entry::new(key, status).most(best.max).with("tol", tol).with("shape", shape).with("over", best.over);
    if best.any && best.max > 0.0 {
        e = e.with("where", at()).with("a", best.a).with("b", best.b);
    }
    match note {
        Some(n) => e.with("note", n),
        None => e,
    }
}

/// The place of an element in each axis.
fn unravel(mut i: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for (o, n) in out.iter_mut().zip(shape).rev() {
        *o = i % (*n).max(1);
        i /= (*n).max(1);
    }
    out
}

fn compare_array(a: &Bake, b: &Bake, key: &str, tol: f64) -> Entry {
    let (xa, xb) = (&a.arrays[key], &b.arrays[key]);
    let (sa, sb) = (&xa.shape, &xb.shape);
    let mut note = None;
    if sa != sb {
        let by_frame = sa.len() == sb.len() && sa[1..] == sb[1..] && matches!(xa.axes[0], Axis::Frame);
        if !by_frame || (sa[0] != 1 && sb[0] != 1) {
            return Entry::new(key, "shape").with("shape_a", sa.clone()).with("shape_b", sb.clone());
        }
        note = Some(format!("held once in {}, per frame in the other", if sa[0] == 1 { "A" } else { "B" }));
    }
    let shape: Vec<usize> = sa.iter().zip(sb).map(|(p, q)| *p.max(q)).collect();
    for (x, bake, side) in [(xa, a, "A"), (xb, b, "B")] {
        if bake.part(&x.run, 0, x.len()).is_none() {
            let said = format!("{side}'s {} is too short for it (or it is misaligned)", x.run.file);
            return Entry::new(key, "shape").with("note", said);
        }
    }
    let (ka, kb) = (xa.run.kind, xb.run.kind);
    let best = if note.is_none() {
        compare(a.part(&xa.run, 0, xa.len()), ka, b.part(&xb.run, 0, xb.len()), kb, tol)
    } else {
        let row: usize = shape[1..].iter().product();
        let at = |s: &[usize], k: usize| if s[0] > 1 { k * row } else { 0 };
        let rows = (0..shape[0]).map(|k| {
            let got = compare(a.part(&xa.run, at(sa, k), row), ka, b.part(&xb.run, at(sb, k), row), kb, tol);
            got.map(|g| Best { at: k * row + g.at, ..g })
        });
        rows.collect::<Option<Vec<_>>>().map(|r| r.into_iter().fold(Best::default(), Best::then))
    };
    let best = best.unwrap_or_default();
    let place = || unravel(best.at, &shape).iter().zip(&xa.axes).map(|(i, x)| a.label(*i, x)).collect::<Vec<_>>().join(", ");
    result(key, best, tol, place, json!(shape), note)
}

fn numbers(x: &Bake, a: &Arr) -> Vec<f64> {
    let mut out = Vec::new();
    a.run.kind.read(x.part(&a.run, 0, a.len()).unwrap_or_default(), &mut out);
    out
}

/// The frames on which a bake draws what the rows of `key` move, or `None` when it cannot tell: a lit mesh's matrix by its
/// `shown`; a node by its own; an armature's joints by every node and lit mesh it deforms (one without a `shown` row is drawn
/// on every frame).
fn drawn(x: &Bake, key: &str, n: usize) -> Option<Vec<bool>> {
    let row = |k: &str| match x.arrays.get(k) {
        None => Some(vec![true; n]),
        Some(a) => Some(numbers(x, a)).filter(|r| r.len() == n).map(|r| r.into_iter().map(|v| v > 0.0).collect()),
    };
    let own = |k: String| x.arrays.contains_key(&k).then(|| row(&k)).flatten();
    if let Some(mesh) = key.strip_suffix("matrix").filter(|m| m.ends_with('/')) {
        return own(format!("{mesh}shown"));
    }
    if let Some(name) = key.strip_prefix("nodes/") {
        return own(format!("shown/{name}"));
    }
    let arm = key.strip_prefix("joints/")?;
    let of = |list: &Value| -> Vec<String> {
        items(list).iter().filter(|e| e["armature"].as_str() == Some(arm)).map(|e| named(&e["name"])).collect()
    };
    let mut users: Vec<String> = of(&x.doc["nodes"]).iter().map(|n| format!("shown/{n}")).collect();
    users.extend(of(&x.doc["lit"]["meshes"]).iter().map(|n| format!("lit.meshes/{n}/shown")));
    let mut out: Option<Vec<bool>> = None;
    for u in users {
        let r = row(&u)?;
        out = Some(out.map_or_else(|| r.clone(), |o| o.iter().zip(&r).map(|(a, b)| *a || *b).collect()));
    }
    out
}

/// An entry over the tolerance whose differing frames all draw nothing it moves in either bake as class "hidden". One that
/// also differs on drawn frames stays "over", measured on those frames only. Else the entry as it was.
fn hidden_only(a: &Bake, b: &Bake, e: Entry, tol: f64) -> Entry {
    let moved = e.key.ends_with("/matrix") || e.key.starts_with("nodes/") || e.key.starts_with("joints/");
    if e.status != "over" || !moved {
        return e;
    }
    let (xa, xb) = (&a.arrays[&e.key], &b.arrays[&e.key]);
    let n = xa.shape[0].max(xb.shape[0]);
    let (Some(da), Some(db)) = (drawn(a, &e.key, n), drawn(b, &e.key, n)) else { return e };
    let (va, vb) = (numbers(a, xa), numbers(b, xb));
    let row: usize = xa.shape[1..].iter().product();
    let at = |v: &[f64], x: &Arr, k: usize, j: usize| v[if x.shape[0] > 1 { k * row + j } else { j }];
    let (mut off, mut seen, mut best) = (0, 0, Best::default());
    for k in 0..n {
        let (mut differs, shown) = (false, da[k] || db[k]);
        for j in 0..row {
            let (p, q) = (at(&va, xa, k, j), at(&vb, xb, k, j));
            let d = apart(p, q);
            differs |= d > tol;
            if shown {
                best = best.then(Best { max: d, at: k * row + j, a: p, b: q, over: (d > tol) as usize, any: true });
            }
        }
        off += differs as usize;
        seen += (differs && shown) as usize;
    }
    if off == 0 || off == seen {
        return e;
    }
    if seen == 0 {
        let mut e = e.with("note", format!("only on {off} frames both bakes draw nothing it moves"));
        e.status = "hidden".to_owned();
        return e;
    }
    let (k, j) = (best.at / row, best.at % row);
    let mut place = vec![a.label(k, &Axis::Frame)];
    place.extend(unravel(j, &xa.shape[1..]).iter().zip(&xa.axes[1..]).map(|(i, x)| a.label(*i, x)));
    let note = format!("+{} frames both bakes draw nothing it moves (not counted)", off - seen);
    e.most(best.max).with("where", place.join(", ")).with("a", best.a).with("b", best.b).with("over", best.over).with("note", note)
}

/// Whether the triangles of two geometries differ only by how some polygons are cut: as many rows, those that differ with the
/// same edges round them and the same materials (a curve's flat cap, whose corners tie, comes out another valid way).
fn retriangulated(a: &Bake, b: &Bake, x: &Part, y: &Part) -> bool {
    let read = |b: &Bake, p: &Part| {
        let mut v = Vec::new();
        p.run.kind.read(b.part(&p.run, 0, p.rows * p.cols).unwrap_or_default(), &mut v);
        v
    };
    let (ta, tb) = (read(a, x), read(b, y));
    if x.cols < 3 || ta.len() != tb.len() || ta == tb {
        return false;
    }
    let differ = || ta.chunks_exact(x.cols).zip(tb.chunks_exact(x.cols)).filter(|(p, q)| p != q);
    if differ().any(|(p, q)| p[3..] != q[3..]) {
        return false;
    }
    let edges = |rows: &mut dyn Iterator<Item = &[f64]>| {
        // an edge two of the triangles share is inside
        let mut all: BTreeSet<(i64, i64)> = BTreeSet::new();
        for t in rows {
            for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let e = (i.min(j) as i64, i.max(j) as i64);
                if !all.remove(&e) {
                    all.insert(e);
                }
            }
        }
        all
    };
    edges(&mut differ().map(|d| d.0)) == edges(&mut differ().map(|d| d.1))
}

/// Each part of a frame-by-frame object on every frame, through the geometry each bake shows there.
fn compare_geoms(a: &Bake, b: &Bake, key: &str, tols: &Tol) -> Vec<Entry> {
    let (ga, gb) = (&a.geoms[key], &b.geoms[key]);
    let (fa, fb) = (&ga.frames, &gb.frames);
    if fa.len() != fb.len() {
        return vec![Entry::new(key, "shape").with("note", format!("frames {} against {}", fa.len(), fb.len()))];
    }
    let mut out = Vec::new();
    let frame = |k: usize| a.label(k, &Axis::Frame);
    let odd: Vec<usize> = (0..fa.len()).filter(|k| (fa[*k] >= 0) != (fb[*k] >= 0)).collect();
    if let Some(&k) = odd.first() {
        let said = |f: i64| if f >= 0 { "shown" } else { "hidden" };
        let place = format!("{}: {} in A, {} in B", frame(k), said(fa[k]), said(fb[k]));
        let e = Entry::new(format!("{key}/shown"), "over").most(f64::INFINITY);
        out.push(e.with("over", odd.len()).with("tol", 0.0).with("where", place));
    }
    // each pair of geometries once, at the first frame that shows it
    let mut pairs: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for k in (0..fa.len()).filter(|k| fa[*k] >= 0 && fb[*k] >= 0) {
        pairs.entry((fa[k] as usize, fb[k] as usize)).or_insert(k);
    }
    if let (Some(sa), Some(sb)) = (&ga.slots, &gb.slots) {
        let bad: Vec<usize> = pairs.iter().filter(|((i, j), _)| sa[*i] != sb[*j]).map(|(_, k)| *k).collect();
        if let Some(k) = bad.iter().min() {
            let e = Entry::new(format!("{key}/slots"), "over").most(f64::INFINITY);
            out.push(e.with("tol", 0.0).with("over", bad.len()).with("where", frame(*k)));
        }
    }
    let parts: BTreeSet<&String> = ga.geoms.iter().chain(&gb.geoms).flat_map(BTreeMap::keys).collect();
    for part in parts {
        let key = format!("{key}/{part}");
        let tol = tols.of(&key);
        let both: Vec<_> = pairs.iter().map(|((i, j), k)| (*i, *j, *k, ga.geoms[*i].get(part), gb.geoms[*j].get(part))).collect();
        if let Some(gone) = both.iter().find(|p| p.3.is_none() || p.4.is_none()) {
            let side = if gone.3.is_some() { "missing_in_b" } else { "missing_in_a" };
            out.push(Entry::new(key, side).with("where", frame(gone.2)));
            continue;
        }
        let both: Vec<(usize, usize, usize, &Part, &Part)> =
            both.into_iter().filter_map(|(i, j, k, x, y)| Some((i, j, k, x?, y?))).collect();
        if both.is_empty() {
            out.push(Entry::new(key, "equal").most(0.0).with("tol", tol).with("shape", json!([0])));
            continue;
        }
        let odd: Vec<_> = both.iter().filter(|p| (p.3.rows, p.3.cols) != (p.4.rows, p.4.cols)).collect();
        if let Some((_, _, k, x, y)) = odd.first() {
            let e = Entry::new(key, "shape").with("where", frame(*k)).with("shape_a", json!([x.rows, x.cols]));
            out.push(e.with("shape_b", json!([y.rows, y.cols])).with("over", odd.len()));
            continue;
        }
        let one = |(_, _, _, x, y): &(usize, usize, usize, &Part, &Part)| -> (bool, Option<Best>) {
            if part == "triangles" && retriangulated(a, b, x, y) {
                return (true, Some(Best::default()));
            }
            let n = x.rows * x.cols;
            (false, compare(a.part(&x.run, 0, n), x.run.kind, b.part(&y.run, 0, n), y.run.kind, tol))
        };
        let got: Vec<(bool, Option<Best>)> = both.par_iter().map(one).collect();
        if let Some(i) = got.iter().position(|g| g.1.is_none()) {
            let e = Entry::new(key, "shape").with("where", frame(both[i].2));
            out.push(e.with("note", "a file is too short for it"));
            continue;
        }
        let (mut best, mut at, mut cut) = (Best::default(), 0, 0);
        for (i, (again, g)) in got.into_iter().enumerate() {
            let g = g.unwrap_or_default();
            cut += again as usize;
            if g.any && (!best.any || g.max > best.max) {
                at = i;
            }
            best = best.then(g);
        }
        let place = || {
            let (i, j, k, x, _) = both[at];
            let names = ga.fields.get(part).or_else(|| gb.fields.get(part));
            let value = names.map(|n| a.label(best.at % x.cols, n)).unwrap_or_default();
            let word = if part == "triangles" { "triangle" } else { "vertex" };
            format!(
                "{} (first of the frames showing geometry {i} in A, {j} in B), {word} {}, {value}",
                frame(k),
                best.at / x.cols
            )
        };
        let note = (cut > 0).then(|| {
            format!("{cut} of {} geometries triangulate a polygon otherwise (the same boundary edges)", both.len())
        });
        let mut e = result(&key, best, tol, place, json!([both.len(), "rows"]), note);
        if cut > 0 && e.status == "equal" {
            e.status = "within".to_owned();
        }
        out.push(e);
    }
    out
}

/// The largest difference of a word's part over its frames, the frame, and where on it.
type Worst = BTreeMap<String, (f64, usize, String)>;

/// The geometry record of a screen type word.
fn screen_word<'a>(x: &'a mkr::bake::Bake, name: &str) -> Result<&'a mkr::bake::ByFrame> {
    let screen = x.doc.lit.as_ref().and_then(|l| l.screen.as_ref());
    let word = screen.and_then(|s| s.meshes.iter().find(|m| m.name == name)).and_then(|m| m.by_frame.as_ref());
    word.with_context(|| format!("screen type {name}: no by_frame record"))
}

/// The largest difference of two tables of `cols` numbers a row, and where it is; infinite for two of other sizes.
fn farthest<T: Copy + Into<f64>>(cols: usize, x: &[T], y: &[T]) -> (f64, String) {
    if x.len() != y.len() {
        return (f64::INFINITY, format!("shape ({}, {cols}) against ({}, {cols})", x.len() / cols, y.len() / cols));
    }
    let apart = x.iter().zip(y).map(|(x, y)| apart((*x).into(), (*y).into())).enumerate();
    let most = apart.fold((0, -1.0), |m, d| if d.1 > m.1 { d } else { m });
    (most.1, format!("element {}, {}", most.0 / cols, most.0 % cols))
}

/// Every screen type word on each frame it shows, decoded from each bake's lit.bin.
fn compare_screen(a: &Bake, b: &Bake, tols: &Tol) -> Result<Vec<Entry>> {
    let mut out = Vec::new();
    for key in a.screen.symmetric_difference(&b.screen) {
        out.push(Entry::new(key.clone(), if a.screen.contains(key) { "missing_in_b" } else { "missing_in_a" }));
    }
    let both: Vec<&String> = a.screen.intersection(&b.screen).collect();
    if both.is_empty() {
        return Ok(out);
    }
    let (ra, rb) = (mkr::bake::Bake::open(&a.folder)?, mkr::bake::Bake::open(&b.folder)?);
    let word = |key: &&String| -> Result<Vec<Entry>> {
        let name = key.trim_start_matches("lit.screen/");
        let (wa, wb) = (screen_word(&ra, name)?, screen_word(&rb, name)?);
        let (na, nb) = (wa.frames.len(), wb.frames.len());
        if na != nb {
            return Ok(vec![Entry::new(key.as_str(), "shape").with("note", format!("frames {na} against {nb}"))]);
        }
        let mut worst: Worst = BTreeMap::new();
        let mut far = |part: &str, k: usize, d: f64, at: String| {
            let w = worst.entry(part.to_owned()).or_insert((-1.0, k, String::new()));
            if d > w.0 {
                *w = (d, k, at);
            }
        };
        for k in (0..na).filter(|k| wa.frames[*k] >= 0 || wb.frames[*k] >= 0) {
            let (da, db) = (mkr::screen_geo::decode(&ra, wa, k, true)?, mkr::screen_geo::decode(&rb, wb, k, true)?);
            let (da, db) = match (da, db) {
                (None, None) => continue,
                (Some(x), Some(y)) => (x, y),
                _ => {
                    far("shown", k, f64::INFINITY, "shown in one bake only".to_owned());
                    continue;
                }
            };
            let mut put = |name: &str, (d, at): (f64, String)| far(name, k, d, at);
            put("position", farthest(3, da.position.as_flattened(), db.position.as_flattened()));
            put("normal", farthest(3, da.normal.as_flattened(), db.normal.as_flattened()));
            put("triangles", farthest(3, &da.triangles, &db.triangles));
            for (name, (c, x)) in &da.attrs {
                let y = db.attrs.get(name).map_or(&[][..], |y| &y.1);
                put(&format!("attributes/{name}"), farthest(*c, x, y));
            }
        }
        Ok(worst
            .into_iter()
            .map(|(part, (max, k, at))| {
                let key = format!("{key}/{part}");
                let tol = tols.of(&key);
                let status = if max > tol { "over" } else if max > 0.0 { "within" } else { "equal" };
                let e = Entry::new(key, status).most(max.max(0.0)).with("tol", tol);
                if max > 0.0 { e.with("where", format!("{}, {at}", a.label(k, &Axis::Frame))) } else { e }
            })
            .collect())
    };
    let told: Vec<Vec<Entry>> = both.par_iter().map(word).collect::<Result<_>>()?;
    out.extend(told.into_iter().flatten());
    Ok(out)
}

// ---------------------------------------------------------------------------------------------- JSON and files
/// The differences of two JSON values outside some paths: the first [`JSON_KEEP`], and how many there are.
struct JsonDiff<'a> {
    skip: Vec<&'a str>,
    tol: f64,
    path: String,
    kept: Vec<(String, Value, Value)>,
    count: usize,
}

/// Whether a path matches a pattern whose only wildcard is `*`.
fn star(s: &[u8], p: &[u8]) -> bool {
    let (mut i, mut j, mut back) = (0, 0, None);
    while i < s.len() {
        if j < p.len() && p[j] == b'*' {
            back = Some((i, j));
            j += 1;
        } else if j < p.len() && p[j] == s[i] {
            i += 1;
            j += 1;
        } else if let Some((bi, bj)) = back {
            back = Some((bi + 1, bj));
            (i, j) = (bi + 1, bj + 1);
        } else {
            return false;
        }
    }
    p[j..].iter().all(|c| *c == b'*')
}

fn brief(v: &Value) -> Value {
    let s = pyjson::dumps(v, Style::UTF8).unwrap_or_default();
    if s.chars().count() <= 120 { v.clone() } else { json!(format!("{}...", crate::common::head(&s, 117))) }
}

impl JsonDiff<'_> {
    fn differ(&mut self, a: Value, b: Value) {
        self.count += 1;
        if self.kept.len() < JSON_KEEP {
            self.kept.push((self.path.clone(), a, b));
        }
    }

    /// Compares at the path one step further.
    fn at(&mut self, step: &str, f: impl FnOnce(&mut Self)) {
        let len = self.path.len();
        if len > 0 {
            self.path.push('/');
        }
        self.path.push_str(step);
        if !self.skip.iter().any(|p| star(self.path.as_bytes(), p.as_bytes())) {
            f(self);
        }
        self.path.truncate(len);
    }

    fn compare(&mut self, a: &Value, b: &Value) {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                let keys: BTreeSet<&String> = x.keys().chain(y.keys()).collect();
                for k in keys {
                    self.at(k, |d| match (x.get(k), y.get(k)) {
                        (Some(p), Some(q)) => d.compare(p, q),
                        (p, q) => {
                            let said = |v: Option<&Value>| v.map_or_else(|| json!("<missing>"), brief);
                            d.differ(said(p), said(q));
                        }
                    });
                }
            }
            (Value::Array(x), Value::Array(y)) if x.len() != y.len() => {
                self.differ(json!(format!("{} items", x.len())), json!(format!("{} items", y.len())));
            }
            (Value::Array(x), Value::Array(y)) => {
                if !x.is_empty() && x.iter().chain(y).all(Value::is_number) {
                    let far = x.iter().zip(y).map(|(p, q)| (p.as_f64().unwrap_or(0.0) - q.as_f64().unwrap_or(0.0)).abs());
                    let most = far.enumerate().fold((0, -1.0), |m, d| if d.1 > m.1 { d } else { m });
                    if most.1 > self.tol {
                        let i = most.0;
                        let len = self.path.len();
                        self.path.push_str(&format!("/{i}"));
                        self.differ(x[i].clone(), y[i].clone());
                        self.path.truncate(len);
                    }
                    return;
                }
                x.iter().zip(y).for_each(|(p, q)| self.at("#", |d| d.compare(p, q)));
            }
            (Value::Number(p), Value::Number(q)) => {
                if (p.as_f64().unwrap_or(0.0) - q.as_f64().unwrap_or(0.0)).abs() > self.tol {
                    self.differ(a.clone(), b.clone());
                }
            }
            _ if a != b => self.differ(brief(a), brief(b)),
            _ => {}
        }
    }
}

fn json_diff(a: &Value, b: &Value, tol: f64, skip: &[&str]) -> (Vec<(String, Value, Value)>, usize) {
    let mut d = JsonDiff { skip: skip.to_vec(), tol, path: String::new(), kept: Vec::new(), count: 0 };
    d.compare(a, b);
    (d.kept, d.count)
}

/// Whether two image files show the same pixels (one without opacity against one that is opaque: the same).
fn same_pixels(a: &[u8], b: &[u8]) -> bool {
    let read = |b: &[u8]| image::load_from_memory(b).ok().map(|i| i.into_rgba8());
    read(a).is_some_and(|a| read(b).is_some_and(|b| a == b))
}

/// A file no array covers: its bytes.
fn compare_file(a: &Bake, b: &Bake, f: &str) -> Entry {
    if !b.files.contains(f) || !a.files.contains(f) {
        return Entry::new(f, if a.files.contains(f) { "missing_in_b" } else { "missing_in_a" });
    }
    let (x, y) = (a.bytes(f), b.bytes(f));
    if x == y {
        return Entry::new(f, "equal").most(0.0);
    }
    let short = x.len().min(y.len());
    let at = if x.len() == y.len() { x.iter().zip(y).position(|(p, q)| p != q).unwrap_or(short) } else { short };
    if same_pixels(x, y) {
        return Entry::new(f, IMAGE_SAME).with("note", format!("bytes differ from byte {at}, decoded pixels the same"));
    }
    Entry::new(f, "over").most(f64::INFINITY).with("where", format!("byte {at}")).with("note", "bytes differ")
}

/// Two bakes compared.
pub struct Report {
    pub ok: bool,
    a: PathBuf,
    b: PathBuf,
    tol: f64,
    /// The worst first.
    entries: Vec<Entry>,
    json_differences: usize,
    check_worst_mm: [Value; 2],
    seconds: f64,
    counts: Map<String, Value>,
}

/// Compares two bakes; `tols` are tolerances as `--tol` takes them.
pub fn diff(a_dir: &Path, b_dir: &Path, tols: &[String]) -> Result<Report> {
    let t0 = Instant::now();
    let tols = Tol::new(tols)?;
    let (a, b) = rayon::join(|| Bake::open(a_dir), || Bake::open(b_dir));
    let (a, b) = (a?, b?);
    let mut out = Vec::new();
    if (a.n, a.frame0) != (b.n, b.frame0) {
        let said = format!("A frames {} + {}, B {} + {}", a.frame0, a.n, b.frame0, b.n);
        out.push(Entry::new("frames", "shape").with("note", said));
    }
    // a bake whose scene.glb is not written yet is not missing its entries
    let no_glb = a.glb.is_none() || b.glb.is_none();
    let glb_files: BTreeSet<&str> = if no_glb { [a.glb_file.as_str(), &b.glb_file].into() } else { BTreeSet::new() };
    let keys: BTreeSet<&String> = a.arrays.keys().chain(b.arrays.keys()).collect();
    let keys: Vec<&String> = keys.into_iter().filter(|k| !(no_glb && k.starts_with("glb/"))).collect();
    let one = |key: &&String| match (a.arrays.get(*key), b.arrays.get(*key)) {
        (Some(x), None) => Entry::new(key.as_str(), "missing_in_b").with("shape_a", x.shape.clone()),
        (None, Some(y)) => Entry::new(key.as_str(), "missing_in_a").with("shape_b", y.shape.clone()),
        _ => {
            let tol = tols.of(key);
            hidden_only(&a, &b, compare_array(&a, &b, key, tol), tol)
        }
    };
    out.par_extend(keys.par_iter().map(one));
    for key in a.geoms.keys().chain(b.geoms.keys()).collect::<BTreeSet<_>>() {
        match (a.geoms.contains_key(key), b.geoms.contains_key(key)) {
            (true, true) => out.extend(compare_geoms(&a, &b, key, &tols)),
            (true, false) => out.push(Entry::new(key.as_str(), "missing_in_b")),
            _ => out.push(Entry::new(key.as_str(), "missing_in_a")),
        }
    }
    out.extend(compare_screen(&a, &b, &tols)?);
    // the files no array covers
    let mut covered: BTreeSet<&str> = a.arrays.values().chain(b.arrays.values()).map(|x| x.run.file.as_str()).collect();
    covered.extend(a.covers.iter().chain(&b.covers).map(String::as_str));
    let rest: Vec<&String> = a.files.union(&b.files).collect();
    let rest = rest.into_iter().filter(|f| *f != "bake.json" && !covered.contains(f.as_str()) && !glb_files.contains(f.as_str()));
    out.extend(rest.map(|f| compare_file(&a, &b, f)));
    for f in covered.iter().filter(|f| **f != "bake.json" && !glb_files.contains(**f)) {
        match (a.files.contains(*f), b.files.contains(*f)) {
            (true, true) => {}
            (false, false) => out.push(Entry::new(*f, "problem").with("note", "named by both bakes, in neither")),
            (false, _) => out.push(Entry::new(*f, "missing_in_a")),
            _ => out.push(Entry::new(*f, "missing_in_b")),
        }
    }
    // bake.json beyond its arrays
    let skip = [&JSON_SKIP[..], &JSON_SKIP_MORE].concat();
    let (told, mut json_differences) = json_diff(&a.doc, &b.doc, tols.of("bake.json"), &skip);
    let said = |p: String, x: Value, y: Value| Entry::new(p, "json").with("a", x).with("b", y);
    out.extend(told.into_iter().map(|(p, x, y)| said(format!("bake.json:{p}"), x, y)));
    if let (Some(x), Some(y)) = (&a.glb, &b.glb) {
        let (told, n) = json_diff(x, y, tols.of("glb"), &GLB_SKIP);
        json_differences += n;
        out.extend(told.into_iter().map(|(p, x, y)| said(format!("glb:{p}"), x, y)));
    }
    let (ma, mb) = (a.marks(), b.marks());
    for m in ma.symmetric_difference(&mb) {
        let side = if ma.contains(m) { "A" } else { "B" };
        let note = format!("{} floats a row, scope {}: only in {side}", m.1, m.2.as_deref().unwrap_or("None"));
        out.push(Entry::new(format!("per_frame:{}", m.0), "marks").with("note", note));
    }
    for (side, x) in [("A", &a), ("B", &b)] {
        out.extend(x.problems.iter().map(|p| Entry::new(format!("layout:{side}"), "problem").with("note", p.as_str())));
    }
    for e in out.iter_mut().filter(|e| e.status == "over" && e.key.starts_with("lit.points/")) {
        if e.max.is_some_and(|m| m <= POINTS) {
            e.status = "points".to_owned();
            e.more.insert("note".into(), json!(format!("within {}", pyjson::g(POINTS))));
        }
    }
    let rank = |e: &Entry| match e.status.as_str() {
        "missing_in_a" | "missing_in_b" | "shape" => 0,
        "marks" | "json" | "problem" => 1,
        _ => 2,
    };
    out.sort_by(|x, y| {
        let max = |e: &Entry| e.max.unwrap_or(0.0);
        rank(x).cmp(&rank(y)).then(max(y).total_cmp(&max(x))).then_with(|| x.key.cmp(&y.key))
    });
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    out.iter().for_each(|e| *counts.entry(&e.status).or_default() += 1);
    Ok(Report {
        ok: out.iter().all(|e| PASSED.contains(&e.status.as_str())),
        a: a_dir.to_owned(),
        b: b_dir.to_owned(),
        tol: tols.default,
        json_differences,
        check_worst_mm: [&a, &b].map(|x| x.doc["lit"]["check"]["worst_mm"].clone()),
        seconds: round(t0.elapsed().as_secs_f64(), 2),
        counts: counts.into_iter().map(|(k, n)| (k.to_owned(), json!(n))).collect(),
        entries: out,
    })
}

impl Report {
    pub fn json(&self) -> Value {
        let [a, b] = &self.check_worst_mm;
        json!({"a": self.a, "b": self.b, "tol": self.tol, "ok": self.ok,
               "arrays": self.entries.iter().map(Entry::json).collect::<Vec<_>>(),
               "json_differences": self.json_differences, "check_worst_mm": {"a": a, "b": b}, "seconds": self.seconds,
               "counts": self.counts})
    }
}

/// whether two bakes hold the same scene, array by array
#[derive(clap::Args, Debug)]
pub struct Args {
    pub a: PathBuf,
    pub b: PathBuf,
    /// the largest absolute difference allowed (default 1e-5), or GLOB=TOL for the arrays whose key matches GLOB (the last
    /// match wins)
    #[arg(long)]
    pub tol: Vec<String>,
    /// write the whole report here
    #[arg(long)]
    pub json: Option<PathBuf>,
    /// list every array, not only those that differ and the 20 worst
    #[arg(long)]
    pub all: bool,
}

pub fn run(args: Args) -> Result<()> {
    for d in [&args.a, &args.b] {
        if !d.join("bake.json").is_file() {
            return Err(usage(format_args!("{} is not a bake (no bake.json)", d.display())));
        }
    }
    let rep = diff(&args.a, &args.b, &args.tol)?;
    let mut shown = 0;
    for e in &rep.entries {
        let within = e.status == "within";
        if args.all || !["equal", "within"].contains(&e.status.as_str()) || (within && shown < 20) {
            println!("{}", e.line());
            shown += within as usize;
        }
    }
    if rep.json_differences > JSON_KEEP {
        println!("... {} more JSON differences", rep.json_differences - JSON_KEEP);
    }
    let worst = rep.entries.iter().find_map(|e| e.max.filter(|m| *m > 0.0).map(|m| (e, m)));
    let worst = worst.map_or_else(|| "-".to_owned(), |(e, m)| {
        format!("{} {}", e.key, if m.is_finite() { exponent(m) } else { "inf".to_owned() })
    });
    let [a, b] = &rep.check_worst_mm;
    println!(
        "{} within {}: {} entries {}; worst {worst}; self-check worst mm A {} B {}; {} s",
        if rep.ok { "SAME" } else { "DIFFERENT" },
        pyjson::g(rep.tol),
        rep.entries.len(),
        Value::from(rep.counts.clone()).repr(),
        a.repr(),
        b.repr(),
        pyjson::float(rep.seconds)
    );
    if let Some(p) = &args.json {
        write(p, pyjson::dumps(&rep.json(), KEPT)?)?;
    }
    ended(if rep.ok { 0 } else { 1 })
}
