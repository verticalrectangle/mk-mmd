#![cfg(feature = "ribbonmesh")]
//! Ribbon surfaces against Blender's (tests/blender/ribbonmesh_cases.py): each node alone on a poly spline, then the
//! whole tree; and (ignored) every by-frame geometry of the beds' ribbons against their golden bakes.

mod common;

use mkr_rig::ribbonmesh::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

type V3 = [f32; 3];

#[derive(Deserialize, Default)]
#[serde(default)]
struct Out {
    position: Vec<V3>,
    attrs: HashMap<String, serde_json::Value>,
    normals: Vec<V3>,
    faces: Vec<Vec<u32>>,
    triangles: Vec<[u32; 3]>,
    materials: Vec<u32>,
}

#[derive(Deserialize)]
struct Case {
    points: Vec<V3>,
    attrs: HashMap<String, serde_json::Value>,
    out: Out,
    #[serde(default)]
    start: f32,
    #[serde(default)]
    end: f32,
    #[serde(default)]
    count: usize,
    #[serde(default)]
    kind: String,
    #[serde(default)]
    resolution: usize,
    #[serde(default)]
    aspect: f64,
    #[serde(default)]
    half: f64,
    #[serde(default)]
    spacing: f64,
    #[serde(default)]
    cap: f64,
    #[serde(default)]
    cap_cuts: u32,
    #[serde(default)]
    materials: usize,
    #[serde(default)]
    grow: f32,
    #[serde(default)]
    tail: f32,
    #[serde(default)]
    thick: f32,
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

fn data() -> std::path::PathBuf {
    std::env::var_os("RIBBONMESH_CASES")
        .map(Into::into)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ribbonmesh"))
}

fn family(name: &str) -> Vec<Case> {
    let f: File = serde_json::from_slice(&common::read(data().join(format!("{name}.json"))).unwrap()).unwrap();
    f.cases
}

/// Every case of the files `<prefix>*.json`.
fn prefixed(prefix: &str) -> Vec<Case> {
    let mut names: Vec<String> = common::read_dir(data())
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().into_string().ok())
        .filter(|n| n.starts_with(prefix) && n.ends_with(".json"))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no {prefix}*.json");
    names.iter().flat_map(|n| family(n.trim_end_matches(".json"))).collect()
}

fn floats(v: &serde_json::Value) -> Vec<f32> {
    serde_json::from_value(v.clone()).unwrap()
}
fn vecs(v: &serde_json::Value) -> Vec<V3> {
    serde_json::from_value(v.clone()).unwrap()
}

/// The chain's points with the generic cases' attributes: `v` (a vector) as `f`, `f` (a float) as `w`.
fn chain(c: &Case) -> Vec<Point> {
    let v = vecs(&c.attrs["v"]);
    let f = floats(&c.attrs["f"]);
    c.points.iter().enumerate().map(|(i, &p)| Point { p, f: v[i], w: f[i], s: 0.0 }).collect()
}

/// Values compared: how many, how many bit-equal, the largest difference.
#[derive(Default, Debug)]
struct Tally {
    values: usize,
    equal: usize,
    worst: f64,
}

impl Tally {
    fn add(&mut self, a: &[f32], b: &[f32]) {
        for (x, y) in a.iter().zip(b) {
            self.values += 1;
            if x.to_bits() == y.to_bits() || (*x == 0.0 && *y == 0.0) {
                self.equal += 1;
            }
            self.worst = self.worst.max((*x as f64 - *y as f64).abs());
        }
    }
    fn add3(&mut self, a: &[V3], b: &[V3]) {
        self.add(a.as_flattened(), b.as_flattened());
    }
    fn report(&self, what: &str) {
        println!("{what}: {} values, {} bit-equal ({:.2} %), largest difference {:.3e}", self.values, self.equal,
            100.0 * self.equal as f64 / self.values.max(1) as f64, self.worst);
    }
}

fn compare_points(c: &Case, got: &[Point], t: &mut Tally) {
    assert_eq!(got.len(), c.out.position.len(), "point count");
    let p: Vec<V3> = got.iter().map(|q| q.p).collect();
    t.add3(&p, &c.out.position);
    let f: Vec<V3> = got.iter().map(|q| q.f).collect();
    t.add3(&f, &vecs(&c.out.attrs["v"]));
    let w: Vec<f32> = got.iter().map(|q| q.w).collect();
    t.add(&w, &floats(&c.out.attrs["f"]));
}

#[test]
fn trim_cases() {
    let mut t = Tally::default();
    for c in family("trim") {
        let pts = chain(&c);
        let mut acc = Vec::new();
        lengths(&pts, &mut acc);
        let mut out = Vec::new();
        trim(&pts, &acc, c.start, c.end, &mut out);
        compare_points(&c, &out, &mut t);
    }
    t.report("trim");
    assert_eq!(t.equal, t.values, "trim: Blender's bits");
}

#[test]
fn resample_cases() {
    let mut t = Tally::default();
    for c in family("resample") {
        let pts = chain(&c);
        let mut acc = Vec::new();
        lengths(&pts, &mut acc);
        let mut out = Vec::new();
        resample(&pts, &acc, c.count, &mut out);
        compare_points(&c, &out, &mut t);
    }
    t.report("resample");
    assert_eq!(t.equal, t.values, "resample: Blender's bits");
}

#[test]
fn subdivide_cases() {
    let mut t = Tally::default();
    for c in family("subdivide") {
        let pts = chain(&c);
        let cuts: Vec<u32> = serde_json::from_value(c.attrs["c"].clone()).unwrap();
        let mut out = Vec::new();
        subdivide(&pts, &cuts, &mut out);
        compare_points(&c, &out, &mut t);
    }
    t.report("subdivide");
    assert_eq!(t.equal, t.values, "subdivide: Blender's bits");
}

#[test]
fn frames_cases() {
    let (mut tan, mut nrm, mut len, mut tilted) = (Tally::default(), Tally::default(), Tally::default(), Tally::default());
    for c in family("frames") {
        let pts = chain(&c);
        let mut fr = Vec::new();
        frames(&pts, &mut fr);
        let mut acc = Vec::new();
        lengths(&pts, &mut acc);
        tan.add3(&fr.iter().map(|f| f.tangent).collect::<Vec<_>>(), &vecs(&c.out.attrs["tan"]));
        let mut n = Tally::default();
        n.add3(&fr.iter().map(|f| f.normal).collect::<Vec<_>>(), &vecs(&c.out.attrs["nrm"]));
        assert!(n.worst < 1e-5, "{}: normals off by {}", c.kind, n.worst);
        nrm.add3(&fr.iter().map(|f| f.normal).collect::<Vec<_>>(), &vecs(&c.out.attrs["nrm"]));
        len.add(&acc, &floats(&c.out.attrs["par"]));
        len.add(&vec![*acc.last().unwrap(); acc.len()], &floats(&c.out.attrs["len"]));
        let tilt = floats(&c.attrs["f"]);
        let tn: Vec<V3> = fr.iter().zip(&tilt).map(|(f, &a)| turn(f.normal, f.tangent, a)).collect();
        tilted.add3(&tn, &vecs(&c.out.attrs["tnrm"]));
    }
    tan.report("tangent");
    nrm.report("normal");
    len.report("lengths");
    tilted.report("tilted normal");
    assert_eq!(tan.equal, tan.values, "tangents: Blender's bits");
    assert_eq!(len.equal, len.values, "lengths: Blender's bits");
    assert!(tilted.worst < 1e-5);
}

#[test]
fn sweep_cases() {
    let (mut pos, mut nor) = (Tally::default(), Tally::default());
    for c in family("sweep") {
        let pts = chain(&c);
        let mut fr = Vec::new();
        frames(&pts, &mut fr);
        let tilt = floats(&c.attrs["f"]);
        let radius = floats(&c.attrs["r"]);
        for (i, f) in fr.iter_mut().enumerate() {
            f.normal = turn(f.normal, f.tangent, tilt[i]);
            f.radius = radius[i];
        }
        let (unit, prof) = profile(c.resolution, c.aspect as f32);
        let nv = pts.len() * c.resolution;
        let mut p = vec![[0.0; 3]; nv];
        sweep(&pts, &fr, &prof, &mut p);
        let mut quads = Vec::new();
        faces(pts.len(), c.resolution, &mut quads);
        let mut tris = vec![[0; 3]; 2 * quads.len()];
        split(&quads, &p, &mut tris);
        let mut n = vec![[0.0; 3]; nv];
        vertex_normals(&quads, &p, &mut Vec::new(), &mut n);
        assert_eq!(nv, c.out.position.len());
        let pv: Vec<V3> = (0..nv).map(|v| unit[v % c.resolution]).collect();
        let mut tp = Tally::default();
        tp.add3(&pv, &vecs(&c.out.attrs["pv"]));
        assert_eq!(tp.equal, tp.values, "the profile's points: Blender's bits");
        assert_eq!(quads.iter().map(|q| q.to_vec()).collect::<Vec<_>>(), c.out.faces);
        assert_eq!(tris, c.out.triangles);
        pos.add3(&p, &c.out.position);
        nor.add3(&n, &c.out.normals);
    }
    pos.report("sweep positions");
    nor.report("sweep normals");
    assert!(pos.worst < 1e-6);
    assert!(nor.worst < 1e-4);
}

#[test]
fn tree_cases() {
    for style in ["crayon", "toothpaste", "neon", "halo"] {
        let (mut pos, mut nor, mut tips) = (Tally::default(), Tally::default(), Tally::default());
        let mut meshes = 0;
        for c in prefixed(&format!("tree_{style}_")) {
            let settings = Settings {
                resolution: c.resolution,
                half: c.half,
                aspect: c.aspect,
                spacing: c.spacing,
                near: 1.5 * c.spacing, // the case's tree stored the product of its f64 spacing as f32
                cap: c.cap,
                cap_cuts: c.cap_cuts,
                materials: c.materials,
            };
            let rb = Ribbon::new(&settings, &c.points, &vecs(&c.attrs["mk_f"]), &floats(&c.attrs["mk_w"])).unwrap();
            let mut w = rb.work();
            let (mut p, mut n) = (vec![[0.0; 3]; rb.max_vertices()], vec![[0.0; 3]; rb.max_vertices()]);
            let (mut t, mut m) = (vec![[0; 3]; rb.max_triangles()], vec![0; rb.max_triangles()]);
            let s = rb.eval(c.grow, c.tail, c.thick, &mut w, &mut p, &mut n, &mut t, &mut m).unwrap();
            let what = format!("{style} grow {} tail {} thick {}", c.grow, c.tail, c.thick);
            assert_eq!(s.vertices, c.out.position.len(), "{what}: vertices");
            assert_eq!(s.triangles, c.out.triangles.len(), "{what}: triangles");
            assert_eq!(&t[..s.triangles], &c.out.triangles[..], "{what}: triangles");
            assert_eq!(&m[..s.triangles], &c.out.materials[..], "{what}: materials");
            if s.vertices > 0 {
                meshes += 1;
                let pv: Vec<V3> = (0..s.vertices).map(|v| rb.pv(v)).collect();
                let mut tp = Tally::default();
                tp.add3(&pv, &vecs(&c.out.attrs["mk_pv"]));
                assert_eq!(tp.equal, tp.values, "{what}: mk_pv");
            }
            pos.add3(&p[..s.vertices], &c.out.position);
            // the end rings (radius 0: the dome's tips, vertices on one point) apart from the body
            let r = c.resolution;
            for (v, (a, b)) in n[..s.vertices].iter().zip(&c.out.normals).enumerate() {
                let tip = v < r || v >= s.vertices - r;
                if tip { &mut tips } else { &mut nor }.add(a, b);
            }
        }
        pos.report(&format!("tree {style} ({meshes} meshes) positions"));
        nor.report(&format!("tree {style} normals but the tips"));
        tips.report(&format!("tree {style} normals at the tips"));
        assert!(pos.worst < 1e-6, "{style}: positions off by {}", pos.worst);
        assert!(nor.worst < 1e-3, "{style}: normals off by {}", nor.worst);
        assert!(tips.worst < 1e-3, "{style}: normals at the tips off by {}", tips.worst);
    }
}

/// The CPU time this thread has run (ns), from /proc.
#[cfg(feature = "anim")]
fn thread_cpu_ns() -> u64 {
    common::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|s| s.split_whitespace().next().and_then(|x| x.parse().ok()))
        .unwrap_or(0)
}

/// Little-endian 32-bit words.
#[cfg(feature = "anim")]
fn le32(b: &[u8]) -> impl Iterator<Item = u32> + '_ {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
}

/// A mesh dump's array (`mkmmd/blender/mesh_dump.py`) as f32.
#[cfg(feature = "anim")]
fn dump_array(dir: &Path, name: &str) -> Vec<f32> {
    let meta: serde_json::Value = serde_json::from_slice(&common::read(dir.join("mesh.json")).unwrap()).unwrap();
    let a = &meta["arrays"][name];
    assert_eq!(a["dtype"], "<f4", "{name}");
    let off = a["offset"].as_u64().unwrap() as usize;
    let n: usize = a["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).product();
    let bin = common::read(dir.join("mesh.bin")).unwrap();
    le32(&bin[off..off + 4 * n]).map(f32::from_bits).collect()
}

/// The beds' ribbons against their golden bakes (`RIBBON_BED`: the folder `ribbons.json` and the centre lines'
/// mesh dumps are in, from a Blender build of the bed; `RIBBON_GOLDEN`: the bed's golden, its `dumps/23_save` scene
/// file giving (Grow, Tail, Thick) per frame through the property store, `bake/` the bake). Every by-frame geometry:
/// vertex and triangle counts, triangles and their slots (bake.bin), positions and normals (lit.bin, object space).
#[cfg(feature = "anim")]
#[test]
#[ignore]
fn bed() {
    use mkr_rig::anim::Animation;
    use mkr_rig::scene::{Owner, Scene};
    let bed = std::path::PathBuf::from(std::env::var_os("RIBBON_BED").expect("RIBBON_BED"));
    let golden = std::path::PathBuf::from(std::env::var_os("RIBBON_GOLDEN").expect("RIBBON_GOLDEN"));
    let info: serde_json::Value = serde_json::from_slice(&common::read(bed.join("ribbons.json")).unwrap()).unwrap();
    let scene = Scene::read(golden.join("dumps/23_save")).unwrap();
    let anim = Animation::new(&scene).unwrap();
    let mut values = vec![0.0; anim.len()];
    let bake: serde_json::Value = serde_json::from_slice(&common::read(golden.join("bake/bake.json")).unwrap()).unwrap();
    let bin = common::read(golden.join("bake/bake.bin")).unwrap();
    let lit = common::read(golden.join("bake/lit.bin")).unwrap();
    let f32s = |b: &[u8], off: usize, n: usize| -> Vec<f32> { le32(&b[off..off + 4 * n]).map(f32::from_bits).collect() };
    let frame0 = bake["frame0"].as_f64().unwrap();
    let mut cpu = 0u64;
    let mut made = 0usize;
    for (name, r) in info.as_object().unwrap() {
        let dump = bed.join(name);
        let pos: Vec<V3> = dump_array(&dump, "position").chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mk_f: Vec<V3> = dump_array(&dump, "attr:mk_f").chunks(3).map(|c| [c[0], c[1], c[2]]).collect();
        let mk_w = dump_array(&dump, "attr:mk_w");
        let settings = Settings {
            resolution: r["resolution"].as_u64().unwrap() as usize,
            half: r["half"].as_f64().unwrap(),
            aspect: r["aspect"].as_f64().unwrap(),
            spacing: r["spacing"].as_f64().unwrap(),
            near: 1.5 * r["spacing"].as_f64().unwrap(),
            cap: 1.0,
            cap_cuts: 5,
            materials: r["materials"].as_u64().unwrap() as usize,
        };
        let rb = Ribbon::new(&settings, &pos, &mk_f, &mk_w).unwrap();
        let mut w = rb.work();
        let (mut p, mut n) = (vec![[0.0; 3]; rb.max_vertices()], vec![[0.0; 3]; rb.max_vertices()]);
        let (mut t, mut m) = (vec![[0; 3]; rb.max_triangles()], vec![0; rb.max_triangles()]);
        let owner = Owner { collection: "objects".into(), name: name.clone(), embedded: None };
        let slots: Vec<usize> = ["Grow", "Tail", "Thick"]
            .iter()
            .map(|k| {
                let id = r["ids"][k].as_str().unwrap();
                anim.slot(&owner, &format!("modifiers[\"Ribbon\"][\"{id}\"]"), 0).expect("a driven input")
            })
            .collect();
        let bf = bake["by_frame"].as_array().unwrap().iter().find(|b| b["name"] == name.as_str()).expect("by_frame");
        let lm = bake["lit"]["meshes"].as_array().unwrap().iter().find(|b| b["name"] == name.as_str()).expect("lit mesh");
        let (bb_frames, bb_geoms) = (bf["frames"].as_array().unwrap(), bf["geoms"].as_array().unwrap());
        let (lit_frames, lit_geoms) = (lm["by_frame"]["frames"].as_array().unwrap(), lm["by_frame"]["geoms"].as_array().unwrap());
        let blender_values = r["values"].as_array().unwrap();
        let (mut tp, mut tn, mut inputs) = (Tally::default(), Tally::default(), Tally::default());
        let (mut frames, mut empty) = (0, 0);
        for (k, fk) in bb_frames.iter().enumerate() {
            anim.eval(frame0 + k as f64, &mut values).unwrap();
            let gtt: Vec<f32> = slots.iter().map(|&s| values[s] as f32).collect();
            let bl: Vec<f32> = serde_json::from_value(blender_values[k].clone()).unwrap();
            inputs.add(&gtt, &bl);
            let g = fk.as_i64().unwrap();
            if g < 0 {
                continue;
            }
            frames += 1;
            let c0 = thread_cpu_ns();
            let s = rb.eval(gtt[0], gtt[1], gtt[2], &mut w, &mut p, &mut n, &mut t, &mut m).unwrap();
            cpu += thread_cpu_ns() - c0;
            made += 1;
            let geo = bb_geoms[g as usize].as_array().unwrap();
            let u = |i: usize| geo[i].as_u64().unwrap() as usize;
            let what = format!("{name} frame {} (k {k})", frame0 + k as f64);
            assert_eq!(s.vertices, u(1), "{what}: vertices");
            assert_eq!(s.triangles, u(3), "{what}: triangles");
            if s.vertices == 0 {
                empty += 1;
                assert!(lit_frames[k].as_i64().unwrap() < 0 || lit_geoms[lit_frames[k].as_i64().unwrap() as usize]["vertices"] == 0);
                continue;
            }
            let bt = f32s(&bin, 4 * u(2), 4 * u(3));
            for (i, q) in bt.chunks(4).enumerate() {
                let want = [q[0] as u32, q[1] as u32, q[2] as u32];
                assert_eq!(t[i], want, "{what}: triangle {i}");
                assert_eq!(m[i], q[3] as u32, "{what}: triangle {i}'s slot");
            }
            let lg = &lit_geoms[lit_frames[k].as_u64().unwrap() as usize];
            assert_eq!(lg["vertices"].as_u64().unwrap() as usize, s.vertices, "{what}: lit vertices");
            let lp = f32s(&lit, lg["attributes"]["position"]["offset"].as_u64().unwrap() as usize, 3 * s.vertices);
            let ln = f32s(&lit, lg["attributes"]["normal"]["offset"].as_u64().unwrap() as usize, 3 * s.vertices);
            // lit.bin holds them in glTF's axes: (x, z, −y)
            let gl = |v: &[V3]| -> Vec<f32> { v.iter().flat_map(|a| [a[0], a[2], -a[1]]).collect() };
            tp.add(&gl(&p[..s.vertices]), &lp);
            tn.add(&gl(&n[..s.vertices]), &ln);
            // lit's triangles: bake.bin's grouped by slot (stable)
            let lt: Vec<u32> = le32(&lit[lg["triangles"]["offset"].as_u64().unwrap() as usize..][..12 * s.triangles]).collect();
            let mut order: Vec<usize> = (0..s.triangles).collect();
            order.sort_by_key(|&i| m[i]);
            let grouped: Vec<u32> = order.iter().flat_map(|&i| t[i]).collect();
            assert_eq!(grouped, lt, "{what}: lit triangles");
        }
        println!("{name}: {frames} frames shown ({empty} empty), {} geometries", bb_geoms.len());
        inputs.report(&format!("{name} (Grow, Tail, Thick) from the scene file against Blender's"));
        tp.report(&format!("{name} positions"));
        tn.report(&format!("{name} normals"));
        assert!(tp.worst < 1e-5, "{name}: positions off by {}", tp.worst);
    }
    println!("{made} meshes: {:.4} CPU s (one thread)", cpu as f64 * 1e-9);
}
