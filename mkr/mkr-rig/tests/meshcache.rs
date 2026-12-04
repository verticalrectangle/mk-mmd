#![cfg(feature = "meshcache")]
//! A mesh played from a point cache, against Blender (tests/blender/meshcache_cases.py): positions within 2e-5,
//! corner normals within 1e-4, triangles the same, on every frame of every case. `bench13` (ignored; run in release
//! with `--ignored --nocapture`): the bench's six straps from their PC2 files against the by-frame geometry Blender's
//! bake holds in lit.bin, on every frame each is shown.

mod common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mkr_rig::math::DVec3;
use mkr_rig::meshcache::*;
use mkr_rig::scene::{Modifier, Scene};
use rayon::prelude::*;
use serde::Deserialize;

const POSITIONS: f64 = 2e-5;
const NORMALS: f64 = 1e-4;

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/meshcache")
}

#[derive(Deserialize)]
struct Row {
    frame: f64,
    eval: Option<f64>,
    positions: Vec<f64>,
    corner_normals: Vec<f64>,
    tri_corners: Vec<u32>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    mesh: String,
    cache: String,
    fps: f64,
    fps_base: f64,
    modifier: Modifier,
    animated: Option<String>,
    frames: Vec<Row>,
}

fn cases() -> Vec<Case> {
    let mut names: Vec<PathBuf> = common::read_dir(data())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("case_"))
        .collect();
    names.sort();
    names.iter().map(|p| serde_json::from_str(&common::read_to_string(p).unwrap()).unwrap()).collect()
}

fn open<'a>(case: &Case, mesh: &'a Mesh) -> anyhow::Result<MeshCache<'a>> {
    let settings = Settings::from_modifier(&case.modifier)?;
    let cache = PointCache::open(data().join(&case.cache), settings.format)?;
    MeshCache::new(mesh, settings, cache, case.fps / case.fps_base)
}

fn worst(a: impl Iterator<Item = f64>) -> f64 {
    a.fold(0.0, f64::max)
}

#[test]
fn cases_against_blender() {
    let mut meshes: HashMap<String, Mesh> = HashMap::new();
    let mut report = Vec::new();
    let mut failed = Vec::new();
    for case in cases() {
        let mesh = meshes.entry(case.mesh.clone()).or_insert_with(|| Mesh::read(data().join(&case.mesh)).unwrap());
        let player = match open(&case, mesh) {
            Ok(p) => p,
            Err(e) => {
                failed.push(format!("{}: {e:#}", case.name));
                continue;
            }
        };
        let normals = Normals::new(mesh).unwrap();
        let mut work = normals.work();
        let mut pos = vec![[0.0f32; 3]; mesh.vertex_count()];
        let mut nor = vec![DVec3::ZERO; mesh.corner_count()];
        let mut tris = vec![[0u32; 3]; normals.triangle_count()];
        let (mut dp, mut dn, mut bad_tris, mut ngon) = (0.0f64, 0.0f64, 0usize, false);
        for row in &case.frames {
            let mut values = player.settings.values;
            if let Some(attr) = &case.animated {
                values.set(attr, row.eval.unwrap()).unwrap();
            }
            match player.positions(row.frame, &values, &mut pos) {
                Ok(()) => {}
                Err(e) => {
                    failed.push(format!("{} frame {}: {e:#}", case.name, row.frame));
                    break;
                }
            }
            dp = dp.max(worst(pos.iter().flatten().zip(&row.positions).map(|(a, b)| (*a as f64 - b).abs())));
            normals.corner_normals(&pos, &mut work, &mut nor).unwrap();
            dn = dn.max(worst(
                nor.iter().flat_map(|n| n.to_array()).zip(&row.corner_normals).map(|(a, b)| (a - b).abs()),
            ));
            match normals.triangles(&pos, &mut tris) {
                Ok(()) => bad_tris += tris.iter().flatten().zip(&row.tri_corners).filter(|(a, b)| a != b).count(),
                Err(_) => ngon = true,
            }
        }
        report.push((case.name.clone(), dp, dn, bad_tris, ngon));
    }
    for (name, dp, dn, bad, ngon) in &report {
        println!("{name:24} positions {dp:.1e} normals {dn:.1e} triangles off {bad}{}", if *ngon { " (n-gons)" } else { "" });
    }
    // The one case Blender plays that we refuse: INTEGRATE over shape keys.
    assert_eq!(failed.len(), 1, "{failed:#?}");
    assert!(failed[0].starts_with("integrate_keys"), "{failed:#?}");
    assert!(failed[0].contains("shape keys"), "{failed:#?}");
    for (name, dp, dn, bad, ngon) in &report {
        assert!(*dp <= POSITIONS, "{name}: positions {dp}");
        // Custom normals on an open fan whose boundary runs straight (span near half a turn): Blender's span there
        // carries its 32-bit rounding at rest, which its stored values inherit (`normals_custom_mixed`: 1.5e-4).
        let tolerance = if name == "normals_custom_mixed" { 2e-4 } else { NORMALS };
        assert!(*dn <= tolerance, "{name}: normals {dn}");
        assert_eq!(*bad, 0, "{name}: triangles");
        assert_eq!(*ngon, name == "normals_ngon", "{name}: n-gons");
    }
}

#[test]
fn refusals() {
    let all = cases();
    let case = all.iter().find(|c| c.name == "scene_linear").unwrap();
    // A cache whose point count is not the mesh's.
    let other = Mesh::read(data().join("mesh_custom_open")).unwrap();
    let err = open(case, &other).err().unwrap().to_string();
    assert!(err.contains("points"), "{err}");
    // Parallel axes, an animated setting that is not a number, a missing vertex group.
    let mut m = case.modifier.clone();
    m.props.0.insert("up_axis".into(), "NEG_Y".into());
    assert!(Settings::from_modifier(&m).unwrap_err().to_string().contains("parallel"));
    let mut values = Settings::from_modifier(&case.modifier).unwrap().values;
    assert!(values.set("forward_axis", 1.0).is_err());
    let mut m = case.modifier.clone();
    m.props.0.insert("vertex_group".into(), "nowhere".into());
    let mesh = Mesh::read(data().join(&case.mesh)).unwrap();
    let settings = Settings::from_modifier(&m).unwrap();
    let cache = PointCache::open(data().join(&case.cache), settings.format).unwrap();
    let err = MeshCache::new(&mesh, settings, cache, 24.0).err().unwrap().to_string();
    assert!(err.contains("nowhere"), "{err}");
}

// ================================================================================================= the bench (ignored)

fn home(p: &str) -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap()).join(p)
}

/// The bench's strap meshes: the folders of their dumps (`~/mk-scratch/native/cache/straps/<object>`).
fn straps() -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(home("mk-scratch/native/cache/straps"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    out.sort();
    out
}

/// The bench build's one file with this extension (its bake folder, its wear table).
fn bench_build(ext: &str) -> PathBuf {
    let build = home("mk-scratch/perf/bench13/proj/build");
    std::fs::read_dir(&build)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|x| x == ext))
        .unwrap_or_else(|| panic!("{}: no .{ext}", build.display()))
}

/// The meshes a skin dump holds (`mesh_<object>` folders).
fn dumped_meshes(dir: &Path) -> Vec<String> {
    let mut out: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.unwrap().file_name().to_str()?.strip_prefix("mesh_").map(str::to_string))
        .collect();
    out.sort();
    out
}

/// An F-curve of constant and linear keys, constant extrapolation (what the wear stage keys `eval_frame` with).
fn keyed(scene: &Scene, object: &str, path: &str) -> Option<(Vec<f32>, Vec<f32>, Vec<u8>)> {
    let anim = scene.anim_of("objects", object, None)?;
    let action = scene.action(anim.action.as_deref()?).ok()?;
    let fc = action.fcurves.iter().map(|&i| &scene.fcurves[i]).find(|f| f.data_path == path)?;
    let k = scene.curve_keys(fc);
    assert!(k.interp.iter().all(|&i| i <= 1), "{object} {path}: keys neither constant nor linear");
    Some((k.frame.to_vec(), k.value.to_vec(), k.interp.to_vec()))
}

fn at(keys: &(Vec<f32>, Vec<f32>, Vec<u8>), frame: f64) -> f64 {
    let (f, v, ip) = keys;
    let i = f.partition_point(|&x| x as f64 <= frame);
    if i == 0 {
        return v[0] as f64;
    }
    if i == f.len() || ip[i - 1] == 0 {
        return v[i - 1] as f64;
    }
    let (f0, f1, v0, v1) = (f[i - 1] as f64, f[i] as f64, v[i - 1] as f64, v[i] as f64);
    v0 + (v1 - v0) * (frame - f0) / (f1 - f0)
}

struct Geom {
    vertices: usize,
    position: usize,
    normal: usize,
    triangles: usize,
    count: usize,
}

#[test]
#[ignore]
fn bench13() {
    let bake = bench_build("bake");
    let wear = bench_build("wear");
    let dumps = home("mk-scratch/native/cache/straps");
    let scene = Scene::read(home("mk-scratch/native/scenes/bench13")).unwrap();
    let fps = scene.scene.fps as f64 / scene.scene.fps_base;
    let doc: serde_json::Value = serde_json::from_slice(&common::read(bake.join("bake.json")).unwrap()).unwrap();
    let frame0 = doc["frame0"].as_f64().unwrap();
    let lit_file = std::fs::File::open(bake.join("lit.bin")).unwrap();
    let lit = unsafe { memmap2::Mmap::map(&lit_file) }.unwrap();
    let f32s = |at: usize, n: usize| -> Vec<f32> {
        lit[at..at + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let u32s = |at: usize, n: usize| -> Vec<u32> {
        lit[at..at + 4 * n].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    let meshes = doc["lit"]["meshes"].as_array().unwrap();
    let mut total_frames = 0usize;
    let mut time = 0.0f64;
    for name in straps().iter().map(String::as_str) {
        let rec = meshes.iter().find(|m| m["name"] == name).unwrap();
        let geoms: Vec<Geom> = rec["by_frame"]["geoms"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| Geom {
                vertices: g["vertices"].as_u64().unwrap() as usize,
                position: g["attributes"]["position"]["offset"].as_u64().unwrap() as usize,
                normal: g["attributes"]["normal"]["offset"].as_u64().unwrap() as usize,
                triangles: g["triangles"]["offset"].as_u64().unwrap() as usize,
                count: g["triangles"]["count"].as_u64().unwrap() as usize,
            })
            .collect();
        let shown: Vec<(usize, usize)> = rec["by_frame"]["frames"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .filter_map(|(k, g)| (g.as_i64().unwrap() >= 0).then(|| (k, g.as_i64().unwrap() as usize)))
            .collect();
        let object = scene.object(name).unwrap();
        let modifier = object.modifiers.iter().find(|m| m.kind == "MESH_CACHE").unwrap();
        let mut settings = Settings::from_modifier(modifier).unwrap();
        // The scene's path is another machine's: the bench's copy, by file name.
        let file = Path::new(&settings.file).file_name().unwrap().to_owned();
        settings.file = wear.join(&file).to_string_lossy().into_owned();
        let mesh = Mesh::read(dumps.join(name)).unwrap();
        let cache = PointCache::open(&settings.file, settings.format).unwrap();
        let player = MeshCache::new(&mesh, settings, cache, fps).unwrap();
        let normals = Normals::new(&mesh).unwrap();
        let keys = keyed(&scene, name, &format!("modifiers[\"{}\"].eval_frame", modifier.name)).unwrap();
        let t0 = Instant::now();
        // Per frame shown: (frame, worst position, worst normal, vertex of it, triangles off).
        let rows: Vec<(f64, f64, f64, usize, usize)> = shown
            .par_iter()
            .map_init(
                || {
                    (
                        normals.work(),
                        vec![[0.0f32; 3]; mesh.vertex_count()],
                        vec![DVec3::ZERO; mesh.corner_count()],
                        vec![[0u32; 3]; normals.triangle_count()],
                    )
                },
                |(work, pos, nor, tris), &(k, g)| {
                    let frame = frame0 + k as f64;
                    let mut values = player.settings.values;
                    values.eval_frame = at(&keys, frame);
                    player.positions(frame, &values, pos).unwrap();
                    normals.corner_normals(pos, work, nor).unwrap();
                    normals.triangles(pos, tris).unwrap();
                    let geom = &geoms[g];
                    assert_eq!(geom.vertices, mesh.vertex_count(), "{name}: lit splits vertices");
                    let lp = f32s(geom.position, geom.vertices * 3);
                    let ln = f32s(geom.normal, geom.vertices * 3);
                    let lt = u32s(geom.triangles, geom.count * 3);
                    // lit: object space in glTF axes (x, z, −y); a vertex's normal its first corner's (all equal).
                    let gl = |p: [f64; 3]| [p[0], p[2], -p[1]];
                    let lp = &lp;
                    let dp = worst(pos.iter().enumerate().flat_map(|(v, p)| {
                        let q = gl([p[0] as f64, p[1] as f64, p[2] as f64]);
                        (0..3).map(move |i| (q[i] - lp[3 * v + i] as f64).abs())
                    }));
                    let (mut dn, mut at_v) = (0.0, 0);
                    for (c, n) in nor.iter().enumerate() {
                        let v = mesh.corner_verts[c] as usize;
                        let q = gl(n.to_array());
                        let d = worst((0..3).map(|i| (q[i] - ln[3 * v + i] as f64).abs()));
                        if d > dn {
                            (dn, at_v) = (d, v);
                        }
                    }
                    let off = tris
                        .iter()
                        .flatten()
                        .zip(&lt)
                        .filter(|(c, v)| mesh.corner_verts[**c as usize] != **v)
                        .count();
                    (frame, dp, dn, at_v, off)
                },
            )
            .collect();
        let dt = t0.elapsed().as_secs_f64();
        time += dt;
        total_frames += rows.len();
        let wp = rows.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
        let wn = rows.iter().max_by(|a, b| a.2.total_cmp(&b.2)).unwrap();
        let off: usize = rows.iter().map(|r| r.4).sum();
        println!(
            "{name:16} {} frames ({:.0} ms): positions worst {:.1e} (frame {}), normals worst {:.1e} (frame {}, vertex {}), triangle corners off {off}",
            rows.len(),
            dt * 1e3,
            wp.1,
            wp.0,
            wn.2,
            wn.0,
            wn.3
        );
        assert!(wp.1 <= POSITIONS, "{name}: positions");
        assert!(wn.2 <= NORMALS, "{name}: normals");
        assert_eq!(off, 0, "{name}: triangles");
    }
    println!("{total_frames} strap frames, {:.0} ms with the comparison ({} threads)", time * 1e3, rayon::current_num_threads());
}

/// The time to play the six straps over every bake frame (positions, corner normals, triangles), frames in
/// parallel, without reading the bake.
#[test]
#[ignore]
fn bench13_time() {
    let wear = bench_build("wear");
    let dumps = home("mk-scratch/native/cache/straps");
    let scene = Scene::read(home("mk-scratch/native/scenes/bench13")).unwrap();
    let fps = scene.scene.fps as f64 / scene.scene.fps_base;
    let t0 = Instant::now();
    let mut setups = Vec::new();
    for name in straps().iter().map(String::as_str) {
        let object = scene.object(name).unwrap();
        let modifier = object.modifiers.iter().find(|m| m.kind == "MESH_CACHE").unwrap();
        let mut settings = Settings::from_modifier(modifier).unwrap();
        settings.file = wear.join(Path::new(&settings.file).file_name().unwrap()).to_string_lossy().into_owned();
        let mesh = Mesh::read(dumps.join(name)).unwrap();
        let keys = keyed(&scene, name, &format!("modifiers[\"{}\"].eval_frame", modifier.name)).unwrap();
        setups.push((mesh, settings, keys));
    }
    let players: Vec<_> = setups
        .iter()
        .map(|(mesh, settings, keys)| {
            let cache = PointCache::open(&settings.file, settings.format).unwrap();
            (MeshCache::new(mesh, settings.clone(), cache, fps).unwrap(), Normals::new(mesh).unwrap(), keys)
        })
        .collect();
    let setup = t0.elapsed().as_secs_f64();
    let frames: Vec<f64> = (361..=3101).map(f64::from).collect();
    // `normals_too`: positions only, or positions, corner normals and triangles.
    let run = |normals_too: bool| -> (usize, f64) {
        let t = Instant::now();
        let n = players
            .iter()
            .map(|(player, normals, keys)| {
                let mesh = player.mesh();
                frames
                    .par_iter()
                    .map_init(
                        || {
                            (
                                normals.work(),
                                vec![[0.0f32; 3]; mesh.vertex_count()],
                                vec![DVec3::ZERO; mesh.corner_count()],
                                vec![[0u32; 3]; normals.triangle_count()],
                            )
                        },
                        |(work, pos, nor, tris), &frame| {
                            let mut values = player.settings.values;
                            values.eval_frame = at(keys, frame);
                            player.positions(frame, &values, pos).unwrap();
                            if normals_too {
                                normals.corner_normals(pos, work, nor).unwrap();
                                normals.triangles(pos, tris).unwrap();
                            }
                            1usize
                        },
                    )
                    .sum::<usize>()
            })
            .sum();
        (n, t.elapsed().as_secs_f64())
    };
    let (n, cold) = run(true);
    let (_, warm) = run(true);
    let (_, positions) = run(false);
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let (_, single) = one.install(|| run(true));
    println!(
        "6 straps x {} frames = {n} meshes on {} threads: {:.0} ms the first time (the caches' pages read), {:.0} ms \
         again ({:.1} us a mesh; positions alone {:.0} ms); one thread {:.0} ms ({:.0} us a mesh); setup (dumps, caches \
         opened, custom normals recovered) {:.0} ms",
        frames.len(),
        rayon::current_num_threads(),
        cold * 1e3,
        warm * 1e3,
        warm * 1e6 / n as f64,
        positions * 1e3,
        single * 1e3,
        single * 1e6 / n as f64,
        setup * 1e3
    );
}

/// Our corner normals on Blender's own evaluated positions against Blender's, for the meshes of a folder written by
/// `bend_dump.py` / skin's `bench_dump.py` (`frames.json`, `mesh_<obj>/`, `blender_<obj>.positions.f32` and
/// `.normals.f32` `[frames, V|L, 3]`): per mesh, corners off at rest (> 1e-6) and on the frames (> 1e-4, > 1e-2,
/// flipped: a negative dot product), all corners of all frames counted. Ours are written beside as
/// `ours_<obj>.normals.f32` `[1 + frames, L, 3]` (rest first) for a look.
fn against(dir: &Path) {
    let doc: serde_json::Value = serde_json::from_slice(&common::read(dir.join("frames.json")).unwrap()).unwrap();
    let (mut all, mut t_all) = ([0usize; 5], 0.0);
    println!("{:28} {:>8} {:>9} {:>9} {:>9} {:>7} {:>8}", "mesh", "corners", "rest>1e-6", ">1e-4", ">1e-2", "flipped", "ms/frame");
    for name in doc["objects"].as_array().unwrap().iter().map(|o| o.as_str().unwrap()) {
        let mesh = Mesh::read(dir.join(format!("mesh_{name}"))).unwrap();
        let (nv, nl) = (mesh.vertex_count(), mesh.corner_count());
        let read = |file: String| -> Vec<f32> {
            common::read(dir.join(file)).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let pos = read(format!("blender_{name}.positions.f32"));
        let nor = read(format!("blender_{name}.normals.f32"));
        let frames = pos.len() / (nv * 3).max(1);
        let normals = match Normals::new(&mesh) {
            Ok(n) => n,
            Err(e) => {
                println!("{name:28} Err: {e:#}");
                continue;
            }
        };
        let mut work = normals.work();
        let mut out = vec![DVec3::ZERO; nl];
        let mut dump: Vec<u8> = Vec::with_capacity((frames + 1) * nl * 12);
        let mut count = [0usize; 5];
        let mut time = 0.0;
        for k in 0..=frames {
            let (p, want): (Vec<[f32; 3]>, &[f32]) = if k == 0 {
                (mesh.positions.clone(), &mesh.rest_corner_normals)
            } else {
                let f = k - 1;
                (pos[f * nv * 3..(f + 1) * nv * 3].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(), &nor[f * nl * 3..(f + 1) * nl * 3])
            };
            let t = Instant::now();
            normals.corner_normals(&p, &mut work, &mut out).unwrap();
            if k > 0 {
                time += t.elapsed().as_secs_f64();
            }
            for (c, n) in out.iter().enumerate() {
                let w = DVec3::new(want[3 * c] as f64, want[3 * c + 1] as f64, want[3 * c + 2] as f64);
                let d = (*n - w).abs().max_element();
                if k == 0 {
                    count[0] += (d > 1e-6) as usize;
                } else {
                    count[1] += (d > 1e-4) as usize;
                    count[2] += (d > 1e-2) as usize;
                    count[3] += (n.dot(w) < 0.0) as usize;
                    count[4] += 1;
                }
                for i in 0..3 {
                    dump.extend_from_slice(&(n[i] as f32).to_le_bytes());
                }
            }
        }
        std::fs::write(dir.join(format!("ours_{name}.normals.f32")), dump).unwrap();
        println!(
            "{name:28} {nl:8} {:9} {:9} {:9} {:7} {:8.2}",
            count[0], count[1], count[2], count[3], time * 1e3 / frames.max(1) as f64
        );
        for i in 0..5 {
            all[i] += count[i];
        }
        t_all += time;
    }
    let pct = |x: usize| 100.0 * x as f64 / all[4].max(1) as f64;
    println!(
        "all: rest>1e-6 {}; frames >1e-4 {} ({:.4} %), >1e-2 {} ({:.4} %), flipped {} ({:.4} %); {:.2} s for the frames, one core",
        all[0], all[1], pct(all[1]), all[2], pct(all[2]), all[3], pct(all[3]), t_all
    );
}

/// The bench's and bed_a's bending meshes on their fit frames (`~/mk-scratch/native/cache/bend/{bench,bed_a}`).
#[test]
#[ignore]
fn bending() {
    for d in ["bench", "bed_a"] {
        println!("== {d}");
        against(&home("mk-scratch/native/cache/bend").join(d));
    }
}

/// The bench's skinned bodies (`~/mk-scratch/native/skin/bench`, skin's dump): our corner normals on Blender's own
/// evaluated positions (rest, then its 12 frames) against Blender's, written beside as `ours_<obj>.normals.f32`
/// `[13, L, 3]` (rest first) for a look, and the count off by more than 1e-4 printed.
#[test]
#[ignore]
fn bodies() {
    let dir = home("mk-scratch/native/skin/bench");
    for name in dumped_meshes(&dir).iter().map(String::as_str) {
        let mesh = Mesh::read(dir.join(format!("mesh_{name}"))).unwrap();
        let (nv, nl) = (mesh.vertex_count(), mesh.corner_count());
        let read = |file: String| -> Vec<f32> {
            common::read(dir.join(file)).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        let pos = read(format!("blender_{name}.positions.f32"));
        let nor = read(format!("blender_{name}.normals.f32"));
        let frames = pos.len() / (nv * 3);
        let t0 = Instant::now();
        let normals = Normals::new(&mesh).unwrap();
        let setup = t0.elapsed().as_secs_f64();
        let mut work = normals.work();
        let mut out = vec![DVec3::ZERO; nl];
        let mut dump: Vec<u8> = Vec::new();
        let mut shapes: Vec<(Vec<[f32; 3]>, Vec<f32>)> = vec![(
            mesh.positions.clone(),
            mesh.custom_normals.as_ref().map(|s| s[0].corner_normals.iter().flatten().copied().collect()).unwrap_or_default(),
        )];
        for k in 0..frames {
            let p = pos[k * nv * 3..(k + 1) * nv * 3].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            shapes.push((p, nor[k * nl * 3..(k + 1) * nl * 3].to_vec()));
        }
        let mut line = Vec::new();
        for (k, (p, want)) in shapes.iter().enumerate() {
            let t = Instant::now();
            normals.corner_normals(p, &mut work, &mut out).unwrap();
            let dt = t.elapsed().as_secs_f64();
            let off = out
                .iter()
                .enumerate()
                .filter(|(c, n)| (0..3).any(|i| (n[i] - want[3 * c + i] as f64).abs() > 1e-4))
                .count();
            for n in &out {
                for i in 0..3 {
                    dump.extend_from_slice(&(n[i] as f32).to_le_bytes());
                }
            }
            line.push(format!("{}{off}", if k == 0 { "rest " } else { "" }));
            if k == 1 {
                line.push(format!("({:.1} ms a frame)", dt * 1e3));
            }
        }
        std::fs::write(dir.join(format!("ours_{name}.normals.f32")), dump).unwrap();
        println!("{name}: {nl} corners, setup {:.0} ms, off >1e-4: {}", setup * 1e3, line.join(" "));
    }
}
