#![cfg(feature = "clip")]
//! `clip` against the Python it ports (`clip`, `fisheye`, and `Clip`, `Reach`, `Depth` of
//! `clip` and `depth` re-implemented over arrays): the cases
//! `tests/clip_cases.py` wrote. Every search result is the Python's to the bit; a fisheye's reach within an ulp
//! (Python's own `math.hypot`); the walk's depths within 1e-12 relative (the camera's inverse, LAPACK's there).

mod common;

use mkr_rig::clip::search::{self, Item, Mesh, Piece, Pieces, Scratch};
use mkr_rig::clip::walk::{self, Camera, Drawn, Kind, Live, Scene, Shot};
use mkr_rig::clip::{self as cl, Cone, Fields, Fisheye, Fit, Panorama, View};
use mkr_rig::math::{DMat4, DVec3, mat4_rows};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

// ------------------------------------------------------------------------------------------------------------ reading
fn b64(s: &str) -> Vec<u8> {
    let val = |c: u8| match c {
        b'A'..=b'Z' => c - b'A',
        b'a'..=b'z' => c - b'a' + 26,
        b'0'..=b'9' => c - b'0' + 52,
        b'+' => 62,
        b'/' => 63,
        _ => panic!("base64: {c}"),
    };
    let s = s.trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for ch in s.chunks(4) {
        let mut n = 0u32;
        for (i, &c) in ch.iter().enumerate() {
            n |= (val(c) as u32) << (18 - 6 * i);
        }
        out.extend_from_slice(&n.to_be_bytes()[1..ch.len()]);
    }
    out
}

#[derive(Deserialize, Clone)]
struct Arr {
    f64: Option<String>,
    f32: Option<String>,
    i64: Option<String>,
    i32: Option<String>,
}

impl Arr {
    fn f(&self) -> Vec<f64> {
        if let Some(s) = &self.f64 {
            return b64(s).chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        }
        let s = self.f32.as_ref().expect("a float array");
        b64(s).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64).collect()
    }
    fn f1(&self) -> f64 {
        self.f()[0]
    }
    fn i(&self) -> Vec<i64> {
        if let Some(s) = &self.i64 {
            return b64(s).chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
        }
        let s = self.i32.as_ref().expect("an integer array");
        b64(s).chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64).collect()
    }
    fn v3(&self) -> Vec<DVec3> {
        self.f().chunks(3).map(DVec3::from_slice).collect()
    }
    fn tris(&self) -> Vec<[u32; 3]> {
        self.i().chunks(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect()
    }
    fn mats(&self) -> Vec<DMat4> {
        self.f().chunks(16).map(|c| mat4_rows(c.try_into().unwrap())).collect()
    }
    fn tri3(&self) -> Vec<[[f64; 3]; 3]> {
        self.f().chunks(9).map(|c| [[c[0], c[1], c[2]], [c[3], c[4], c[5]], [c[6], c[7], c[8]]]).collect()
    }
}

fn load(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/clip").join(format!("{name}.json"));
    serde_json::from_slice(&common::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
}

fn get<T: serde::de::DeserializeOwned>(v: &Value, key: &str) -> T {
    serde_json::from_value(v[key].clone()).unwrap_or_else(|e| panic!("{key}: {e}"))
}

fn view_of(v: &Value) -> View {
    let n = get::<Arr>(v, "num").f();
    View::new(n[0], n[1], [n[2], n[3]], [n[4], n[5]], Fit::from_blender(v["fit"].as_str().unwrap()).unwrap(), cl::MARGIN)
}

/// The same number (NaN as NaN), to the bit but for the sign of a zero.
fn same(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

// ------------------------------------------------------------------------------------------------------------ pieces
/// An object's piece, its vertices and its chunks' boxes.
type Made = (Piece, Vec<DVec3>, Vec<[DVec3; 2]>);

/// Objects as the cases hold them: box, matrix to the camera, and a piece made from the vertices (`CL.Piece(V, F)`).
struct Objects {
    items: Vec<Item>,
    meshes: Vec<Option<Made>>,
}

impl Objects {
    fn of(v: &Value) -> Objects {
        let (mut items, mut meshes) = (Vec::new(), Vec::new());
        for o in v.as_array().unwrap() {
            let (lo, hi, m) = (get::<Arr>(o, "lo").f(), get::<Arr>(o, "hi").f(), get::<Arr>(o, "m").mats()[0]);
            items.push(Item { lo: DVec3::from_slice(&lo), hi: DVec3::from_slice(&hi), m });
            meshes.push(o.get("verts").map(|_| {
                let (vs, ts) = (get::<Arr>(o, "verts").v3(), get::<Arr>(o, "tris").tris());
                let p = Piece::new(&vs, &ts, cl::CHUNK).unwrap();
                let mut b = Vec::new();
                p.boxes(&vs, &mut b).unwrap();
                (p, vs, b)
            }));
        }
        Objects { items, meshes }
    }
}

impl Pieces for Objects {
    fn get(&mut self, i: usize) -> anyhow::Result<Option<Mesh<'_>>> {
        Ok(self.meshes[i].as_ref().map(|(piece, verts, boxes)| Mesh { piece, verts, boxes }))
    }
}

// -------------------------------------------------------------------------------------------------------------- tests
#[test]
fn views_and_near() {
    let f = load("basics");
    for c in f["views"].as_array().unwrap() {
        let v = view_of(&c["view"]);
        let want = get::<Arr>(c, "want").f();
        assert_eq!([v.xl, v.xr, v.yb, v.yt], want[..], "{c}");
    }
    let n = &f["near"];
    let (ds, want, ends, of) = (get::<Arr>(n, "depth").f(), get::<Arr>(n, "near").f(), get::<Arr>(n, "clip_end").f(), get::<Arr>(n, "near_of").f());
    for (i, &d) in ds.iter().enumerate() {
        assert_eq!(cl::near(d).to_bits(), want[i].to_bits(), "near({d})");
        for (j, &e) in ends.iter().enumerate() {
            assert_eq!(cl::near_of(Some(d), e).unwrap().to_bits(), of[i * ends.len() + j].to_bits(), "near_of({d}, {e})");
        }
    }
    assert_eq!(cl::near_of(None, 5.0), None);
}

fn fields(v: &Value) -> (Kind, Fields, f64, f64) {
    let n = get::<Arr>(v, "num").f();
    let fields = Fields {
        panorama: Panorama::from_blender(v["panorama_type"].as_str().unwrap()).unwrap(),
        fisheye_lens: n[0],
        fisheye_fov: n[1],
        sensor_width: n[2],
        sensor_height: n[3],
        shift: [n[4], n[5]],
        polynomial: [n[6], n[7], n[8], n[9], n[10]],
        fit: Fit::from_blender(v["sensor_fit"].as_str().unwrap()).unwrap(),
    };
    (Kind::from_blender(v["type"].as_str().unwrap()).unwrap(), fields, n[11], n[12])
}

/// A fisheye's reach: Python's `math.hypot` (CPython's own) against glibc's, so within an ulp; which lenses mk does
/// not project, exactly.
#[test]
fn fisheye_lenses() {
    let f = load("basics");
    let (mut exact, mut n, mut worst) = (0, 0, 0u64);
    for c in f["lenses"].as_array().unwrap() {
        let (_, fl, _, _) = fields(&c["fields"]);
        let size: [f64; 2] = get(c, "size");
        let got = Fisheye::from_blender(&fl, size);
        match get::<Option<Arr>>(c, "reach") {
            None => assert!(got.is_err(), "{c}: {got:?}"),
            Some(r) => {
                let (want, got) = (r.f1(), got.unwrap().reach());
                let ulps = want.to_bits().abs_diff(got.to_bits());
                worst = worst.max(ulps);
                n += 1;
                exact += (ulps == 0) as usize;
                assert!(ulps <= 1, "{c}: reach {got} against {want}");
            }
        }
    }
    println!("fisheye reach: {exact} of {n} to the bit, the others within {worst} ulp");
    assert!(n > 0);
}

#[test]
fn chunks() {
    let f = load("basics");
    for c in f["chunks"].as_array().unwrap() {
        let centres: Vec<[f64; 3]> = get::<Arr>(c, "centres").f().chunks(3).map(|x| [x[0], x[1], x[2]]).collect();
        let size: usize = get(c, "size");
        let want: Vec<Vec<u32>> = get(c, "want");
        let (mut idx, mut out) = (Vec::new(), Vec::new());
        search::chunks(&centres, size, &mut idx, &mut out);
        let got: Vec<Vec<u32>> = out.iter().map(|&(s, e)| idx[s as usize..e as usize].to_vec()).collect();
        // which of two equally far triangles goes with which half is free: the chunks are as many, as full and as tight
        assert!(got.iter().map(Vec::len).eq(want.iter().map(Vec::len)), "{} centres in chunks of {size}", centres.len());
        let mut all: Vec<u32> = got.iter().flatten().copied().collect();
        all.sort_unstable();
        assert!(all.into_iter().eq(0..centres.len() as u32), "every triangle in one chunk");
        let spread = |v: &[Vec<u32>]| -> f64 {
            v.iter().map(|c| (0..3).map(|a| {
                let at = || c.iter().map(|&i| centres[i as usize][a]);
                at().fold(f64::NEG_INFINITY, f64::max) - at().fold(f64::INFINITY, f64::min)
            }).sum::<f64>()).sum()
        };
        assert!(spread(&got) <= 1.05 * spread(&want) + 1e-9, "{} centres in chunks of {size}: {} against {}", centres.len(), spread(&got), spread(&want));
    }
}

#[test]
fn tri_depth() {
    let f = load("tri_depth");
    let mut n = 0;
    for c in f["tri_depth"].as_array().unwrap() {
        let v = view_of(&c["view"]);
        let (tris, want) = (get::<Arr>(c, "tris").tri3(), get::<Arr>(c, "want").f());
        for (t, w) in tris.iter().zip(&want) {
            let got = search::tri_depth(t, &v);
            assert!(same(got, *w), "{t:?} in {v:?}: {got} against {w}");
            n += 1;
        }
    }
    assert!(n > 0);
}

#[test]
fn boxes_and_pieces() {
    let f = load("boxes");
    for c in f["boxes"].as_array().unwrap() {
        let v = view_of(&c["view"]);
        let (lo, hi, m) = (get::<Arr>(c, "lo").v3(), get::<Arr>(c, "hi").v3(), get::<Arr>(c, "m").mats());
        let (depth, bounds) = (get::<Arr>(c, "depth").f(), get::<Arr>(c, "bounds").f());
        for i in 0..lo.len() {
            let d = search::box_depth(lo[i], hi[i], &m[i], &v);
            assert!(same(d, depth[i]), "box {i}: {d} against {}", depth[i]);
            let b = search::corner_bounds(lo[i], hi[i], &m[i], &v);
            assert!(same(b, bounds[i]), "box {i}: bound {b} against {}", bounds[i]);
        }
    }
    for c in f["pieces"].as_array().unwrap() {
        let (vs, ts, v2) = (get::<Arr>(c, "verts").v3(), get::<Arr>(c, "tris").tris(), get::<Arr>(c, "verts2").v3());
        let p = Piece::new(&vs, &ts, cl::CHUNK).unwrap();
        let want: Vec<Vec<u32>> = get(c, "chunks");
        let got: Vec<Vec<u32>> = (0..p.len()).map(|i| p.chunk(i).to_vec()).collect();
        assert_eq!(got, want);
        let mut b = Vec::new();
        p.boxes(&v2, &mut b).unwrap();
        let (lo, hi) = (get::<Arr>(c, "lo").v3(), get::<Arr>(c, "hi").v3());
        assert_eq!(b.iter().map(|x| x[0]).collect::<Vec<_>>(), lo);
        assert_eq!(b.iter().map(|x| x[1]).collect::<Vec<_>>(), hi);
    }
}

#[test]
fn cones() {
    let f = load("cones");
    let mut n = 0;
    for c in f["cones"].as_array().unwrap() {
        let h = get::<Arr>(c, "half").f();
        let cone = Cone::new(h[0], cl::MARGIN);
        assert_eq!(cone.half.to_bits(), h[1].to_bits());
        let (lo, hi, m) = (get::<Arr>(c, "lo").v3(), get::<Arr>(c, "hi").v3(), get::<Arr>(c, "m").mats());
        let bounds = get::<Arr>(c, "bounds").f();
        for i in 0..lo.len() {
            let b = search::sphere_bounds(lo[i], hi[i], &m[i], &cone);
            assert!(same(b, bounds[i]), "sphere {i} in {cone:?}: {b} against {}", bounds[i]);
        }
        let (tris, want) = (get::<Arr>(c, "tris").tri3(), get::<Arr>(c, "distance").f());
        for (t, w) in tris.iter().zip(&want) {
            let got = search::tri_distance(t, &cone);
            assert!(same(got, *w), "{t:?} in {cone:?}: {got} against {w}");
            n += 1;
        }
    }
    assert!(n > 0);
}

#[test]
fn least_depth() {
    let mut sc = Scratch::default();
    let mut n = 0;
    for name in ["least_a", "least_b"] {
        for c in load(name)["least"].as_array().unwrap() {
            let v = view_of(&c["view"]);
            let mut objs = Objects::of(&c["objects"]);
            let items = objs.items.clone();
            let (d, tri, at) = search::least_depth_of(&items, &mut objs, &v, &mut sc, None).unwrap();
            // begun from its own answer, or from a triangle that is not it, it is the same
            for seed in [tri, tri.map(|(i, _)| (i, 0))] {
                assert!(same(search::least_depth_of(&items, &mut objs, &v, &mut sc, seed).unwrap().0, d));
            }
            // of two as near as each other it names the first, whichever was tried before
            let mut two = Objects::of(&c["objects"]);
            two.items.extend(items.iter().cloned());
            two.meshes.extend(Objects::of(&c["objects"]).meshes);
            let doubled = two.items.clone();
            for seed in [tri, tri.map(|(i, t)| (i + items.len(), t))] {
                assert_eq!(search::least_depth_of(&doubled, &mut two, &v, &mut sc, seed).unwrap().2, at, "of two as near, by the one tried first");
            }
            let want = get::<Arr>(c, "depth").f1();
            let wat: i64 = get(c, "at");
            assert!(same(d, want), "{} objects: {d} against {want}", items.len());
            assert_eq!(at.map_or(-1, |a| a as i64), wat, "{} objects: whose", items.len());
            n += 1;
        }
    }
    assert!(n > 0);
}

#[test]
fn least_distance() {
    let mut sc = Scratch::default();
    let mut n = 0;
    for name in ["distance_a", "distance_b"] {
        for c in load(name)["distance"].as_array().unwrap() {
            let cone = Cone::new(get::<Arr>(c, "half").f1(), cl::MARGIN);
            let mut objs = Objects::of(&c["objects"]);
            let items = objs.items.clone();
            let (d, tri, at) = search::least_distance_of(&items, &mut objs, &cone, &mut sc, None).unwrap();
            // begun from its own answer, or from a triangle that is not it, it is the same
            for seed in [tri, tri.map(|(i, _)| (i, 0))] {
                assert!(same(search::least_distance_of(&items, &mut objs, &cone, &mut sc, seed).unwrap().0, d));
            }
            let want = get::<Arr>(c, "depth").f1();
            let wat: i64 = get(c, "at");
            assert!(same(d, want), "{} objects in {cone:?}: {d} against {want}", items.len());
            assert_eq!(at.map_or(-1, |a| a as i64), wat, "{} objects: whose", items.len());
            n += 1;
        }
    }
    assert!(n > 0);
}

// ------------------------------------------------------------------------------------------------------------- the walk
/// A frame's drawn things, the meshes they name (vertices, triangles), its cameras.
type Frame = (Vec<Drawn>, Vec<Option<[String; 2]>>, HashMap<String, Camera>);

/// The walk case's scene: what each frame draws, the meshes it names, the cameras.
struct Case {
    frames: BTreeMap<i64, Frame>,
    verts: HashMap<String, Vec<DVec3>>,
    tris: HashMap<String, Vec<[u32; 3]>>,
}

impl Case {
    fn read(w: &Value, m: &Value) -> Case {
        let verts = m["verts"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), serde_json::from_value::<Arr>(v.clone()).unwrap().v3())).collect();
        let tris = m["tris"].as_object().unwrap().iter().map(|(k, v)| (k.clone(), serde_json::from_value::<Arr>(v.clone()).unwrap().tris())).collect();
        let mut frames = BTreeMap::new();
        for (f, fr) in w["frames"].as_object().unwrap() {
            let (mut drawn, mut keys) = (Vec::new(), Vec::new());
            for d in fr["drawn"].as_array().unwrap() {
                let b = get::<Arr>(d, "box").f();
                let key: Option<[String; 2]> = get(d, "mesh");
                drawn.push(Drawn {
                    name: get(d, "name"),
                    lo: DVec3::from_slice(&b[0..3]),
                    hi: DVec3::from_slice(&b[3..6]),
                    world: mat4_rows(b[6..22].try_into().unwrap()),
                    mesh: None,
                });
                keys.push(key);
            }
            let cams = fr["cameras"]
                .as_object()
                .unwrap()
                .iter()
                .map(|(k, c)| {
                    let (kind, fl, lens, clip_end) = fields(c);
                    let cam = Camera {
                        world: get::<Arr>(c, "world").mats()[0],
                        kind,
                        lens,
                        sensor_width: fl.sensor_width,
                        sensor_height: fl.sensor_height,
                        fit: fl.fit,
                        shift: fl.shift,
                        clip_end,
                        panorama: fl.panorama,
                        fisheye_lens: fl.fisheye_lens,
                        fisheye_fov: fl.fisheye_fov,
                        polynomial: fl.polynomial,
                    };
                    (k.clone(), cam)
                })
                .collect();
            frames.insert(f.parse().unwrap(), (drawn, keys, cams));
        }
        let mut case = Case { frames, verts, tris };
        let counts: Vec<(i64, usize, [usize; 2])> = case
            .frames
            .iter()
            .flat_map(|(&f, (_, keys, _))| {
                keys.iter().enumerate().filter_map(move |(i, k)| k.as_ref().map(|k| (f, i, k.clone())))
            })
            .map(|(f, i, [v, t])| (f, i, [case.verts[&v].len(), case.tris[&t].len()]))
            .collect();
        for (f, i, c) in counts {
            case.frames.get_mut(&f).unwrap().0[i].mesh = Some(c);
        }
        case
    }

    fn key(&self, frame: i64, name: usize) -> &[String; 2] {
        let (drawn, keys, _) = &self.frames[&frame];
        let i = drawn.iter().position(|d| d.name == name && d.mesh.is_some()).unwrap();
        keys[i].as_ref().unwrap()
    }
}

impl Scene for Case {
    fn drawn(&self, frame: i64, out: &mut Vec<Drawn>) -> anyhow::Result<()> {
        out.clear();
        out.extend_from_slice(&self.frames[&frame].0);
        Ok(())
    }
    fn vertices(&self, frame: i64, name: usize, out: &mut Vec<DVec3>) -> anyhow::Result<()> {
        out.clear();
        out.extend_from_slice(&self.verts[&self.key(frame, name)[0]]);
        Ok(())
    }
    fn triangles(&self, frame: i64, name: usize, out: &mut Vec<[u32; 3]>) -> anyhow::Result<()> {
        out.clear();
        out.extend_from_slice(&self.tris[&self.key(frame, name)[1]]);
        Ok(())
    }
    fn camera(&self, frame: i64, name: &str) -> anyhow::Result<Camera> {
        self.frames[&frame].2.get(name).copied().ok_or_else(|| anyhow::anyhow!("no camera {name} on {frame}"))
    }
}

fn rel(a: f64, b: f64) -> f64 {
    if a == b { 0.0 } else { (a - b).abs() / a.abs().max(b.abs()) }
}

/// The walk case's live cameras (`Clip.__init__` over its shot table).
fn walk_live(w: &Value) -> BTreeMap<i64, Vec<Live>> {
    let shots: Vec<Shot> = w["table"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| Shot {
            keyed: get(e, "keyed"),
            cameras: get::<Vec<(String, [f64; 2])>>(e, "cameras").into_iter().map(|(camera, size)| Live { camera, size }).collect(),
        })
        .collect();
    walk::live(&shots)
}

/// The stage over the frames against `Clip.frame`, `Clip.key` and `Reach` (re-implemented over the same arrays):
/// the same cameras searched on the same frames, the same things found, depths within 1e-12 relative, the same keys
/// and the same `Reach` to the bit; the bake's clip_start on every frame.
#[test]
fn walk() {
    let (w, m) = (load("walk"), load("walk_meshes"));
    let (w, m) = (&w["walk"], &m["walk_meshes"]);
    let case = Case::read(w, m);
    let live = walk_live(w);
    let run = walk::run(&case, &live).unwrap();
    let seen: HashMap<String, (Option<Arr>, Option<usize>)> = get(w, "seen");
    assert_eq!(seen.len(), run.frames.iter().map(|f| f.1.len()).sum::<usize>());
    let mut worst = 0.0f64;
    for (f, s) in &run.frames {
        for (j, got) in s.iter().enumerate() {
            let (d, who) = &seen[&format!("{f},{j}")];
            match (d, got.depth) {
                (None, None) => {}
                (Some(d), Some(g)) => {
                    let e = rel(d.f1(), g);
                    worst = worst.max(e);
                    assert!(e <= 1e-12, "frame {f} camera {j}: {g} against {}", d.f1());
                }
                _ => panic!("frame {f} camera {j}: {:?} against {:?}", got.depth, d.as_ref().map(|d| d.f1())),
            }
            assert_eq!(got.who, *who, "frame {f} camera {j}");
        }
    }
    let keys: Vec<(String, Arr, Arr)> = get(w, "keys");
    assert_eq!(run.keys.len(), keys.len());
    for ((cam, rows), (wcam, wf, wv)) in run.keys.iter().zip(&keys) {
        assert_eq!(cam, wcam);
        assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), wf.i(), "{cam}");
        for (r, v) in rows.iter().zip(wv.f()) {
            assert!(rel(r.1, v) <= 1e-12, "{cam} frame {}: {} against {v}", r.0, r.1);
        }
    }
    let reach = &w["reach"];
    let names: Vec<usize> = get(reach, "names");
    assert_eq!(run.reach.names, names);
    let blocks = reach["blocks"].as_array().unwrap();
    assert_eq!(run.reach.blocks.len(), blocks.len());
    for (got, b) in run.reach.blocks.iter().zip(blocks) {
        assert_eq!(got.block, get::<i64>(b, "block"));
        assert_eq!(got.idx.iter().map(|&i| i as usize).collect::<Vec<_>>(), get::<Vec<usize>>(b, "idx"));
        let flat = |v: &[[f64; 3]]| v.iter().flatten().copied().collect::<Vec<f64>>();
        assert_eq!(flat(&got.lo), get::<Arr>(b, "lo").f(), "block {}", got.block);
        assert_eq!(flat(&got.hi), get::<Arr>(b, "hi").f(), "block {}", got.block);
    }
    let bake: Vec<i64> = get(w, "bake_frames");
    let clip_at: HashMap<String, Arr> = get(w, "clip_at");
    for (cam, rows) in &run.keys {
        let want = clip_at[cam].f();
        for (f, wv) in bake.iter().zip(want) {
            let got = walk::clip_start_at(rows, *f as f64).unwrap();
            assert_eq!(got as f64, wv, "{cam} on bake frame {f}");
        }
    }
    let r = walk::report(&run.keys).unwrap();
    assert_eq!(r.cameras, keys.len());
    println!("walk: {} frames, {} searches, depths within {worst:e} relative; {r:?}", run.frames.len(), seen.len());
}

/// The walk case chunked otherwise (`Scene::chunks`): the static and deforming meshes once, from their first frame;
/// the re-meshed and the now-and-then ones on every frame they are read; no counts read ahead.
struct Chunked<'a> {
    case: &'a Case,
    morph_fixed: bool,
}

impl Scene for Chunked<'_> {
    fn drawn(&self, frame: i64, out: &mut Vec<Drawn>) -> anyhow::Result<()> {
        self.case.drawn(frame, out)
    }
    fn meshes(&self, _: i64, _: &mut Vec<(usize, [usize; 2])>) -> anyhow::Result<()> {
        panic!("counts read though `runs` is false")
    }
    fn chunks(&self, name: usize) -> walk::Chunks {
        match name {
            0 | 1 | 7 => walk::Chunks::Fixed(-4),
            2 if self.morph_fixed => walk::Chunks::Fixed(-4),
            _ => walk::Chunks::EachFrame,
        }
    }
    fn runs(&self) -> bool {
        false
    }
    fn vertices(&self, frame: i64, name: usize, out: &mut Vec<DVec3>) -> anyhow::Result<()> {
        self.case.vertices(frame, name, out)
    }
    fn triangles(&self, frame: i64, name: usize, out: &mut Vec<[u32; 3]>) -> anyhow::Result<()> {
        self.case.triangles(frame, name, out)
    }
    fn camera(&self, frame: i64, name: &str) -> anyhow::Result<Camera> {
        self.case.camera(frame, name)
    }
}

/// Chunked once or on every frame instead of by runs: the same depths, things, keys and `Reach`; a mesh said to be
/// fixed whose triangles change is an `Err`.
#[test]
fn walk_chunked() {
    let (w, m) = (load("walk"), load("walk_meshes"));
    let case = Case::read(&w["walk"], &m["walk_meshes"]);
    let live = walk_live(&w["walk"]);
    let by_runs = walk::run(&case, &live).unwrap();
    let other = walk::run(&Chunked { case: &case, morph_fixed: false }, &live).unwrap();
    assert_eq!(other.frames, by_runs.frames);
    assert_eq!(other.keys, by_runs.keys);
    assert_eq!(other.reach, by_runs.reach);
    let e = walk::run(&Chunked { case: &case, morph_fixed: true }, &live).unwrap_err().to_string();
    assert!(e.contains("thing 2"), "{e}");
}

#[test]
fn not_implemented_is_named() {
    assert!(Fit::from_blender("SIDEWAYS").unwrap_err().to_string().contains("SIDEWAYS"));
    assert!(Kind::from_blender("FISH").unwrap_err().to_string().contains("FISH"));
    assert!(Panorama::from_blender("DOME").unwrap_err().to_string().contains("DOME"));
    let e = Piece::new(&[DVec3::ZERO; 2], &[[0, 1, 2]], cl::CHUNK).unwrap_err().to_string();
    assert!(e.contains("[0, 1, 2]"), "{e}");
    let e = walk::clip_start_at(&[(3, 0.1), (3, 0.2)], 3.0).unwrap_err().to_string();
    assert!(e.contains("two keys on frame 3"), "{e}");
    assert!(walk::clip_start_at(&[], 3.0).is_err());
}

// ----------------------------------------------------------------------------------------------------------- the times
/// The timing scene `clip_cases.py --bench DIR --time` wrote (600 objects, 2 million triangles; DIR in `CLIP_BENCH`).
struct Bench {
    verts: Vec<Vec<DVec3>>,
    tris: Vec<Vec<[u32; 3]>>,
    lo: Vec<DVec3>,
    hi: Vec<DVec3>,
    world: Vec<DMat4>,
    cams: Vec<DMat4>,
    walk_cams: Vec<DMat4>,
    json: Value,
}

impl Bench {
    fn read() -> Bench {
        let dir = std::path::PathBuf::from(std::env::var("CLIP_BENCH").expect("CLIP_BENCH: the folder `clip_cases.py --bench` wrote"));
        let raw = |n: &str| common::read(dir.join(n)).unwrap();
        let f64s = |n: &str| raw(n).chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let i64s = |n: &str| raw(n).chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let (v, t, nv, nt) = (f64s("verts.f64"), i64s("tris.i64"), i64s("nverts.i64"), i64s("ntris.i64"));
        let (mut verts, mut tris, mut a, mut b) = (Vec::new(), Vec::new(), 0, 0);
        for (&n, &m) in nv.iter().zip(&nt) {
            let (n, m) = (n as usize, m as usize);
            verts.push(v[3 * a..3 * (a + n)].chunks(3).map(DVec3::from_slice).collect());
            tris.push(t[3 * b..3 * (b + m)].chunks(3).map(|c| [c[0] as u32, c[1] as u32, c[2] as u32]).collect());
            (a, b) = (a + n, b + m);
        }
        let v3 = |n: &str| f64s(n).chunks(3).map(DVec3::from_slice).collect::<Vec<_>>();
        let m4 = |n: &str| f64s(n).chunks(16).map(|c| mat4_rows(c.try_into().unwrap())).collect::<Vec<_>>();
        let json = serde_json::from_slice(&raw("bench.json")).unwrap();
        Bench { verts, tris, lo: v3("lo.f64"), hi: v3("hi.f64"), world: m4("world.f64"), cams: m4("cams.f64"), walk_cams: m4("walk_cams.f64"), json }
    }

    fn world(&self, i: usize, f: i64) -> DMat4 {
        let mut w = self.world[i];
        let s = 0.003 * f as f64;
        w.w_axis.x += s * (i as f64).sin();
        w.w_axis.y += s * (i as f64).cos();
        w
    }
}

/// Each object's piece; its chunks' boxes made again for each search (as on a new frame).
struct BenchPieces<'a> {
    bench: &'a Bench,
    pieces: &'a [Piece],
    boxes: Vec<Option<Vec<[DVec3; 2]>>>,
}

impl Pieces for BenchPieces<'_> {
    fn get(&mut self, i: usize) -> anyhow::Result<Option<Mesh<'_>>> {
        let (p, v) = (&self.pieces[i], &self.bench.verts[i]);
        let b = self.boxes[i].get_or_insert_with(|| {
            let mut b = Vec::new();
            p.boxes(v, &mut b).unwrap();
            b
        });
        Ok(Some(Mesh { piece: p, verts: v, boxes: b }))
    }
}

/// The search for one camera on 600 objects of 2 million triangles, against `clip`'s on the same arrays
/// (its times in bench.json): `cargo test --release ... --test clip -- --ignored search_time --nocapture`.
#[test]
#[ignore]
fn search_time() {
    let b = Bench::read();
    let t = std::time::Instant::now();
    let pieces: Vec<Piece> = b.verts.iter().zip(&b.tris).map(|(v, t)| Piece::new(v, t, cl::CHUNK).unwrap()).collect();
    println!("{} objects, {} triangles; pieces in {:?} (Python {:.3} s)", pieces.len(), b.tris.iter().map(Vec::len).sum::<usize>(), t.elapsed(), b.json["piece_seconds"].as_f64().unwrap());
    let v = &b.json["view"];
    let view = View::new(35.0, 36.0, [1920.0, 1080.0], [0.0, 0.0], Fit::from_blender(v["fit"].as_str().unwrap()).unwrap(), cl::MARGIN);
    let cone = Cone::new(std::f64::consts::PI / 2.0, cl::MARGIN);
    let mut sc = Scratch::default();
    for (k, c) in b.cams.iter().enumerate() {
        let to = c.inverse();
        let items: Vec<Item> = (0..b.lo.len()).map(|i| Item { lo: b.lo[i], hi: b.hi[i], m: to * b.world[i] }).collect();
        let want = &b.json["cameras"][k];
        for fisheye in [false, true] {
            let reps = 50;
            let mut got = (0.0, None, None);
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let mut p = BenchPieces { bench: &b, pieces: &pieces, boxes: vec![None; pieces.len()] };
                got = if fisheye { search::least_distance_of(&items, &mut p, &cone, &mut sc, None) } else { search::least_depth_of(&items, &mut p, &view, &mut sc, None) }.unwrap();
            }
            let dt = t.elapsed().as_secs_f64() / reps as f64;
            let (wd, wa, ws) = if fisheye { ("distance", "dat", "distance_seconds") } else { ("depth", "at", "seconds") };
            let (d, at, py) = (want[wd].as_f64().unwrap(), want[wa].as_i64().unwrap(), want[ws].as_f64().unwrap());
            println!(
                "camera {k} {}: {:.3} ms, Python {:.1} ms ({:.0}x); {} against {d} ({:e} relative), object {:?} against {at}",
                if fisheye { "fisheye" } else { "perspective" },
                dt * 1e3,
                py * 1e3,
                py / dt,
                got.0,
                rel(got.0, d),
                got.2
            );
            assert!(rel(got.0, d) <= 1e-12 && got.2 == Some(at as usize));
        }
    }
}

struct BenchScene<'a>(&'a Bench);

impl Scene for BenchScene<'_> {
    fn drawn(&self, frame: i64, out: &mut Vec<Drawn>) -> anyhow::Result<()> {
        let b = self.0;
        out.clear();
        out.extend((0..b.lo.len()).map(|i| Drawn { name: i, lo: b.lo[i], hi: b.hi[i], world: b.world(i, frame), mesh: Some([b.verts[i].len(), b.tris[i].len()]) }));
        Ok(())
    }
    fn meshes(&self, _: i64, out: &mut Vec<(usize, [usize; 2])>) -> anyhow::Result<()> {
        let b = self.0;
        out.clear();
        out.extend((0..b.lo.len()).map(|i| (i, [b.verts[i].len(), b.tris[i].len()])));
        Ok(())
    }
    fn vertices(&self, _: i64, name: usize, out: &mut Vec<DVec3>) -> anyhow::Result<()> {
        out.clear();
        out.extend_from_slice(&self.0.verts[name]);
        Ok(())
    }
    fn triangles(&self, _: i64, name: usize, out: &mut Vec<[u32; 3]>) -> anyhow::Result<()> {
        out.clear();
        out.extend_from_slice(&self.0.tris[name]);
        Ok(())
    }
    fn camera(&self, frame: i64, name: &str) -> anyhow::Result<Camera> {
        let k = ["a", "b", "c"].iter().position(|&n| n == name).unwrap();
        let pano = k == 2;
        // FE.blender({"fov": 180, "projection": "equisolid", "fill": "frame"}, [1080, 1920]): its lens and field
        let (w, h) = (1080.0f64, 1920.0f64);
        let r = 0.5 * (36.0 / w.max(h)) * w.hypot(h);
        let half = 180f64.to_radians() / 2.0;
        let f = r / (2.0 * (half / 2.0).sin());
        let rr = 1.01 * r;
        let fov = if rr >= 2.0 * f { 2.0 * std::f64::consts::PI } else { 2.0 * (2.0 * (rr / (2.0 * f)).asin()) };
        Ok(Camera {
            world: self.0.walk_cams[frame as usize * 3 + k],
            kind: if pano { Kind::Pano } else { Kind::Persp },
            lens: 35.0,
            sensor_width: 36.0,
            sensor_height: 24.0,
            fit: Fit::Auto,
            shift: [0.0, 0.0],
            clip_end: 5000.0,
            panorama: Panorama::FisheyeEquisolid,
            fisheye_lens: f,
            fisheye_fov: fov,
            polynomial: [0.0; 5],
        })
    }
}

/// The stage over the bench's 2,741 frames, three cameras each (two perspective, a 180 degree fisheye), on the
/// timing scene moving a little each frame; its first frames against the Python's walk on them.
#[test]
#[ignore]
fn walk_time() {
    let b = Bench::read();
    let frames = (b.walk_cams.len() / 3) as i64;
    let live: BTreeMap<i64, Vec<Live>> = (0..frames)
        .map(|f| (f, ["a", "b", "c"].iter().map(|c| Live { camera: c.to_string(), size: [1080.0, 1920.0] }).collect()))
        .collect();
    let scene = BenchScene(&b);
    let t = std::time::Instant::now();
    let run = walk::run(&scene, &live).unwrap();
    let dt = t.elapsed().as_secs_f64();
    let (pf, ps) = (b.json["walk_frames"].as_f64().unwrap(), b.json["walk_seconds"].as_f64().unwrap());
    println!(
        "walk: {frames} frames x 3 cameras in {dt:.3} s on {} threads ({:.2} ms a frame); the Python {:.1} ms a frame ({:.0} s for {frames}: {:.0}x)",
        rayon::current_num_threads(),
        dt * 1e3 / frames as f64,
        ps * 1e3 / pf,
        ps / pf * frames as f64,
        ps / pf * frames as f64 / dt
    );
    let seen = &b.json["walk_seen"];
    let mut worst = 0.0f64;
    for (f, s) in run.frames.iter().take(pf as usize) {
        for (j, got) in s.iter().enumerate() {
            let w = &seen[format!("{f},{j}")];
            let e = rel(got.depth.unwrap(), w[0].as_f64().unwrap());
            worst = worst.max(e);
            assert!(e <= 1e-12, "frame {f} camera {j}");
            assert_eq!(got.who, Some(w[1].as_u64().unwrap() as usize), "frame {f} camera {j}");
        }
    }
    println!("its first {pf} frames: depths within {worst:e} relative of the Python's, the same objects");
}
