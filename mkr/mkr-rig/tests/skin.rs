#![cfg(feature = "skin")]
//! `skin` against Blender's evaluated meshes (tests/blender/skin_cases.py writes tests/data/skin/).

mod common;

use std::collections::HashMap;
use std::path::PathBuf;

use mkr_rig::math::{DMat4, DVec3, mat4_rows};
use mkr_rig::meshcache::Mesh;
use mkr_rig::skin::bvh::{Bvh, Hit};
use mkr_rig::skin::{ArmatureSpec, BoneSpec, KeyBlockSpec, KeysSpec, ModifierSpec, Skin, Spec};
use serde::Deserialize;

const TOL: f64 = 2e-5;

#[derive(Deserialize)]
struct Block {
    name: String,
    value: f64,
    relative_key: String,
    mute: bool,
    vertex_group: String,
}

#[derive(Deserialize)]
struct Keys {
    use_relative: bool,
    reference_key: String,
    blocks: Vec<Block>,
}

#[derive(Deserialize)]
struct Modifier {
    name: String,
    #[serde(rename = "type")]
    kind: String,
    show_viewport: bool,
    #[serde(default)]
    object: Option<String>,
    #[serde(default)]
    use_vertex_groups: bool,
    #[serde(default)]
    use_bone_envelopes: bool,
    #[serde(default)]
    use_deform_preserve_volume: bool,
    #[serde(default)]
    use_multi_modifier: bool,
    #[serde(default)]
    vertex_group: String,
    #[serde(default)]
    invert_vertex_group: bool,
}

#[derive(Deserialize)]
struct Bone {
    name: String,
    use_deform: bool,
    bbone_segments: i32,
    matrix_local: [f64; 16],
    matrix: [f64; 16],
}

#[derive(Deserialize)]
struct Armature {
    world: [f64; 16],
    pose_position: String,
    bones: Vec<Bone>,
}

#[derive(Deserialize)]
struct Case {
    config: String,
    pose: String,
    expect_err: Option<String>,
    mesh: String,
    world: [f64; 16],
    keys: Option<Keys>,
    show_only_shape_key: bool,
    active_shape_key_index: usize,
    modifiers: Vec<Modifier>,
    armatures: HashMap<String, Armature>,
    positions: Vec<f64>,
    bound_box: Vec<f64>,
}

fn data() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/skin")
}

fn spec(c: &Case) -> (Spec, Vec<(DMat4, Vec<DMat4>)>) {
    let mut names: Vec<&String> = Vec::new();
    for m in &c.modifiers {
        if let Some(o) = &m.object
            && !names.contains(&o)
        {
            names.push(o);
        }
    }
    let armatures = names
        .iter()
        .map(|n| {
            let a = &c.armatures[*n];
            ArmatureSpec {
                object: (*n).clone(),
                rest_position: a.pose_position == "REST",
                bones: a
                    .bones
                    .iter()
                    .map(|b| BoneSpec {
                        name: b.name.clone(),
                        use_deform: b.use_deform,
                        bbone_segments: b.bbone_segments,
                        matrix_local: mat4_rows(&b.matrix_local),
                    })
                    .collect(),
            }
        })
        .collect();
    let poses = names
        .iter()
        .map(|n| {
            let a = &c.armatures[*n];
            (mat4_rows(&a.world), a.bones.iter().map(|b| mat4_rows(&b.matrix)).collect())
        })
        .collect();
    let spec = Spec {
        object: c.mesh.clone(),
        keys: c.keys.as_ref().map(|k| KeysSpec {
            use_relative: k.use_relative,
            reference_key: k.reference_key.clone(),
            blocks: k
                .blocks
                .iter()
                .map(|b| KeyBlockSpec {
                    name: b.name.clone(),
                    relative_key: b.relative_key.clone(),
                    mute: b.mute,
                    vertex_group: b.vertex_group.clone(),
                })
                .collect(),
        }),
        show_only_shape_key: c.show_only_shape_key,
        active_shape_key_index: c.active_shape_key_index,
        modifiers: c
            .modifiers
            .iter()
            .map(|m| ModifierSpec {
                name: m.name.clone(),
                kind: m.kind.clone(),
                show_viewport: m.show_viewport,
                object: m.object.clone(),
                use_vertex_groups: m.use_vertex_groups,
                use_bone_envelopes: m.use_bone_envelopes,
                use_deform_preserve_volume: m.use_deform_preserve_volume,
                use_multi_modifier: m.use_multi_modifier,
                vertex_group: m.vertex_group.clone(),
                invert_vertex_group: m.invert_vertex_group,
            })
            .collect(),
        armatures,
    };
    (spec, poses)
}

#[test]
fn cases() {
    let mut files: Vec<_> = common::read_dir(data())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("case_"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    let mut meshes: HashMap<String, Mesh> = HashMap::new();
    let (mut count, mut refused, mut vertices) = (0, 0, 0usize);
    for file in &files {
        let cases: Vec<Case> = serde_json::from_str(&common::read_to_string(file).unwrap()).unwrap();
        for c in &cases {
            let label = format!("{} {}", c.config, c.pose);
            let mesh = meshes.entry(c.mesh.clone()).or_insert_with(|| Mesh::read(data().join(&c.mesh)).unwrap());
            let (spec, poses) = spec(c);
            let values: Vec<f64> = c.keys.as_ref().map_or(Vec::new(), |k| k.blocks.iter().map(|b| b.value).collect());
            let world = mat4_rows(&c.world);
            let result = Skin::new(mesh, &spec).and_then(|skin| {
                let (mut work, mut out) = (skin.work(), skin.evaluated());
                skin.deform(&values, &world, |i| (poses[i].0, &poses[i].1[..]), &mut work, &mut out).map(|_| out)
            });
            if let Some(want) = &c.expect_err {
                let err = result.err().unwrap_or_else(|| panic!("{label}: evaluated, expected an Err ({want})"));
                let text = format!("{err:#}");
                assert!(text.contains(want.as_str()), "{label}: Err '{text}' does not name '{want}'");
                refused += 1;
                continue;
            }
            let out = result.unwrap_or_else(|e| panic!("{label}: {e:#}"));
            // Blender's bits: every coordinate the float32 Blender wrote (9 significant digits round-trip a float32)
            for (v, p) in out.positions.iter().enumerate() {
                for k in 0..3 {
                    let want = c.positions[3 * v + k] as f32;
                    assert!(p[k].to_bits() == want.to_bits(), "{label}: vertex {v} [{k}] {} where Blender's is {want}", p[k]);
                }
            }
            vertices += out.positions.len();
            for (i, corner) in out.bound_box.iter().enumerate() {
                for k in 0..3 {
                    let want = c.bound_box[3 * i + k] as f32;
                    assert!(corner[k].to_bits() == want.to_bits(), "{label}: bound_box corner {i} [{k}]");
                }
            }
            for (p, w) in out.positions.iter().zip(&out.world) {
                let x = world.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
                assert!((x - *w).length() < 1e-9, "{label}: world position");
            }
            count += 1;
        }
    }
    eprintln!("skin: {count} cases ({vertices} vertices, bound boxes) bit for bit Blender's, {refused} refused as expected");
}

// ============================================================================================================ the BVH

#[derive(Deserialize)]
struct BvhHit {
    location: [f64; 3],
    normal: [f64; 3],
    index: usize,
    distance: f64,
}

#[derive(Deserialize)]
struct Nearest {
    point: [f64; 3],
    distance: Option<f64>,
    hit: Option<BvhHit>,
}

#[derive(Deserialize)]
struct Ray {
    origin: [f64; 3],
    direction: [f64; 3],
    distance: Option<f64>,
    hit: Option<BvhHit>,
}

#[derive(Deserialize)]
struct BvhCase {
    vertices: Vec<f64>,
    polygons: Vec<Vec<u32>>,
    all_triangles: bool,
    nearest: Vec<Nearest>,
    rays: Vec<Ray>,
}

fn v(a: [f64; 3]) -> DVec3 {
    DVec3::from_array(a)
}

/// Ours against Blender's: the largest difference of location, normal and distance; `Err` on a different index or
/// a hit against a miss.
fn hit_diff(ours: Option<Hit>, want: &Option<BvhHit>) -> Result<f64, String> {
    match (ours, want) {
        (None, None) => Ok(0.0),
        (Some(o), Some(w)) => {
            let d = (o.location - v(w.location))
                .abs()
                .max_element()
                .max((o.normal - v(w.normal)).abs().max_element())
                .max((o.distance - w.distance).abs());
            if o.index != w.index {
                return Err(format!("polygon {} where Blender's is {} ({d:.2e} apart)", o.index, w.index));
            }
            Ok(d)
        }
        (o, w) => Err(format!("ours {o:?}, Blender's hit {}", w.is_some())),
    }
}

#[test]
fn bvh_cases() {
    let mut files: Vec<_> = common::read_dir(data())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_str().unwrap().starts_with("bvh_"))
        .collect();
    files.sort();
    assert!(!files.is_empty());
    for file in &files {
        let name = file.file_stem().unwrap().to_str().unwrap().to_string();
        let c: BvhCase = serde_json::from_str(&common::read_to_string(file).unwrap()).unwrap();
        let verts: Vec<DVec3> = c.vertices.chunks_exact(3).map(|p| DVec3::new(p[0], p[1], p[2])).collect();
        let tree = if c.all_triangles {
            let tris: Vec<[u32; 3]> = c.polygons.iter().map(|p| [p[0], p[1], p[2]]).collect();
            Bvh::from_triangles(&verts, &tris).unwrap()
        } else {
            let mut offsets = vec![0u32];
            let mut corners = Vec::new();
            for p in &c.polygons {
                corners.extend_from_slice(p);
                offsets.push(corners.len() as u32);
            }
            Bvh::from_polygons(&verts, &offsets, &corners).unwrap()
        };
        // a different polygon at the same distance (within 1e-6) is a tie: Blender's choice among equal hits
        // follows its tree's order
        let single = |f: usize| {
            let p = &c.polygons[f];
            if c.all_triangles {
                Bvh::from_triangles(&verts, &[[p[0], p[1], p[2]]]).unwrap()
            } else {
                Bvh::from_polygons(&verts, &[0, p.len() as u32], p).unwrap()
            }
        };
        // Blender's hit within 1e-6 of an edge of its polygon: a ray grazing an edge or a vertex, which meets the
        // triangles on one side or the other (or, on the mesh's border, none) by 32-bit rounding
        let on_edge = |w: &BvhHit| {
            let p = &c.polygons[w.index];
            (0..p.len()).any(|i| {
                let (a, b) = (verts[p[i] as usize], verts[p[(i + 1) % p.len()] as usize]);
                let x = v(w.location);
                let t = ((x - a).dot(b - a) / (b - a).length_squared()).clamp(0.0, 1.0);
                (a + (b - a) * t - x).length() < 1e-6
            })
        };
        let mut grazing = 0;
        let mut ties = 0;
        let (mut worst, mut bad) = (0.0f64, Vec::new());
        for (i, q) in c.nearest.iter().enumerate() {
            let lim = q.distance.unwrap_or(f64::INFINITY);
            let ours = tree.find_nearest(v(q.point), lim);
            match hit_diff(ours, &q.hit) {
                Ok(d) => worst = worst.max(d),
                Err(e) => match (ours, &q.hit) {
                    (Some(o), Some(w)) if single(w.index).find_nearest(v(q.point), lim).is_some_and(|h| (h.distance - o.distance).abs() < 1e-6) => ties += 1,
                    _ => bad.push(format!("nearest {i}: {e}")),
                },
            }
        }
        for (i, q) in c.rays.iter().enumerate() {
            let lim = q.distance.unwrap_or(f64::INFINITY);
            let ours = tree.ray_cast(v(q.origin), v(q.direction), lim);
            match hit_diff(ours, &q.hit) {
                Ok(d) => worst = worst.max(d),
                Err(e) => match (ours, &q.hit) {
                    (Some(o), Some(w)) if single(w.index).ray_cast(v(q.origin), v(q.direction), lim).is_some_and(|h| (h.distance - o.distance).abs() < 1e-6) => ties += 1,
                    (Some(o), Some(w)) if on_edge(w) && (o.distance - w.distance).abs() < 1e-6 => grazing += 1,
                    (None, Some(w)) if on_edge(w) => grazing += 1,
                    (Some(o), None) if c.polygons.iter().enumerate().any(|(f, _)| {
                        on_edge(&BvhHit { location: o.location.to_array(), normal: [0.0; 3], index: f, distance: 0.0 })
                    }) => grazing += 1,
                    _ => bad.push(format!("ray {i}: {e}")),
                },
            }
        }
        eprintln!(
            "{name}: {} nearest, {} rays within {worst:.2e}; {ties} ties on another polygon, {grazing} grazing an edge; {} apart",
            c.nearest.len(),
            c.rays.len(),
            bad.len()
        );
        for b in &bad {
            eprintln!("  {b}");
        }
        assert!(bad.is_empty() && worst <= TOL, "{name}");
    }
}

// ========================================================================================================== the bench

/// The bench's skinned meshes against Blender's `to_mesh` on a dozen frames (`~/mk-scratch/native/skin/bench`, made
/// by `skin/bench_dump.py` through `bl` on the bench scene), the poses and shape key values from the truth dump;
/// times. `cargo test --release -p mkr-rig --no-default-features --features skin,truth --offline --test skin --
/// --ignored --nocapture`.
#[cfg(feature = "truth")]
#[test]
#[ignore]
fn bench() {
    use mkr_rig::meshcache::Normals;
    use mkr_rig::scene::Scene;
    use mkr_rig::skin::Evaluated;
    use mkr_rig::truth::Truth;
    use rayon::prelude::*;
    use std::time::Instant;

    #[derive(Deserialize)]
    struct Frames {
        frames: Vec<f64>,
        objects: Vec<String>,
    }
    let root = PathBuf::from(std::env::var("HOME").unwrap()).join("mk-scratch/native");
    let bench = root.join("skin/bench");
    let t = Instant::now();
    let scene = Scene::read(root.join("scenes/bench13")).unwrap();
    let truth = Truth::read(root.join("truth/bench13")).unwrap();
    eprintln!("scene and truth read in {:.2} s", t.elapsed().as_secs_f64());
    let fr: Frames = serde_json::from_str(&common::read_to_string(bench.join("frames.json")).unwrap()).unwrap();
    // the dozen frames as the evaluator's `Frame`s, from the truth dump (for `SceneSkin`)
    let m4 = |a: &[f32]| mat4_rows(&std::array::from_fn(|i| a[i] as f64));
    let layout = mkr_rig::frame::Layout {
        armatures: (0..scene.objects.len()).filter(|&i| scene.objects[i].kind == "ARMATURE").collect(),
        ..Default::default()
    };
    let frames: Vec<mkr_rig::frame::Frame> = fr
        .frames
        .iter()
        .map(|&frame| {
            let f = truth.frame_index(frame).unwrap();
            mkr_rig::frame::Frame {
                frame,
                matrix_world: scene
                    .objects
                    .iter()
                    .map(|o| truth.matrix_world(&o.name, f).map_or(DMat4::IDENTITY, m4))
                    .collect(),
                bones: layout
                    .armatures
                    .iter()
                    .map(|&i| {
                        let o = &scene.objects[i];
                        let arm = scene.armature(o.data.as_deref().unwrap()).unwrap();
                        arm.bones
                            .iter()
                            .map(|b| truth.bone_matrix(&o.name, &b.name, f).map_or(DMat4::IDENTITY, m4))
                            .collect()
                    })
                    .collect(),
                shape_keys: scene
                    .shape_keys
                    .iter()
                    .map(|k| {
                        k.blocks
                            .iter()
                            .map(|b| truth.key_value(&k.name, &b.name, f).map_or(0.0, |x| x as f64))
                            .collect()
                    })
                    .collect(),
                ..Default::default()
            }
        })
        .collect();
    let f32s = |path: PathBuf| -> Vec<f32> {
        common::read(&path).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    };
    for name in &fr.objects {
        let t = Instant::now();
        let mesh = Mesh::read(bench.join(format!("mesh_{name}"))).unwrap();
        let read = t.elapsed().as_secs_f64();
        let t = Instant::now();
        let spec = Spec::from_scene(&scene, name).unwrap();
        let skin = Skin::new(&mesh, &spec).unwrap();
        let built = t.elapsed().as_secs_f64();
        let ob = scene.object(name).unwrap();
        let key = scene.shape_keys_of(ob).unwrap().map(|k| truth.shape_key(&k.name).unwrap());
        // the frame's inputs from the truth dump (truth frame index f)
        let inputs = |f: usize| {
            let keys: Vec<f64> = match key {
                Some(k) => spec.keys.as_ref().unwrap().blocks.iter().map(|b| {
                    let i = k.blocks.iter().position(|n| n == &b.name).unwrap();
                    k.values.frame(f)[i] as f64
                }).collect(),
                None => Vec::new(),
            };
            let m = |a: &[f32]| mat4_rows(&std::array::from_fn(|i| a[i] as f64));
            let world = m(truth.matrix_world(name, f).unwrap());
            let arms: Vec<(DMat4, Vec<DMat4>)> = spec
                .armatures
                .iter()
                .map(|a| {
                    let bones = a.bones.iter().map(|b| m(truth.bone_matrix(&a.object, &b.name, f).unwrap())).collect();
                    (m(truth.matrix_world(&a.object, f).unwrap()), bones)
                })
                .collect();
            (keys, world, arms)
        };
        let (nv, nl, nk) = (mesh.vertex_count(), mesh.corner_count(), fr.frames.len());
        let pos = f32s(bench.join(format!("blender_{name}.positions.f32")));
        let nrm = f32s(bench.join(format!("blender_{name}.normals.f32")));
        let bbox = f32s(bench.join(format!("blender_{name}.bound_box.f32")));
        assert_eq!((pos.len(), nrm.len(), bbox.len()), (nk * nv * 3, nk * nl * 3, nk * 24));
        let normals = Normals::new(&mesh).unwrap();
        let mut nwork = normals.work();
        let mut corner = vec![DVec3::ZERO; nl];
        if let Some(shapes) = &mesh.custom_normals {
            // the rest shape: Cache's normals against the dump's own
            normals.corner_normals(&shapes[0].positions, &mut nwork, &mut corner).unwrap();
            let off = corner
                .iter()
                .zip(&shapes[0].corner_normals)
                .filter(|(n, b)| (**n - DVec3::new(b[0] as f64, b[1] as f64, b[2] as f64)).length() > 1e-4)
                .count();
            eprintln!("  custom normals; at rest {off} of {nl} corners off by more than 1e-4");
        }
        let (mut work, mut out) = (skin.work(), skin.evaluated());
        let (mut worst, mut worst_at, mut worst_box, mut worst_normal) = (0.0f64, (0.0, 0), 0.0f64, 0.0f64);
        let mut per_frame = Vec::new();
        let mut normal_off = Vec::new();
        for (i, &frame) in fr.frames.iter().enumerate() {
            let f = truth.frame_index(frame).unwrap();
            let (keys, world, arms) = inputs(f);
            skin.deform(&keys, &world, |a| (arms[a].0, &arms[a].1[..]), &mut work, &mut out).unwrap();
            let mut fw = 0.0f64;
            for v in 0..nv {
                let b = &pos[(i * nv + v) * 3..(i * nv + v) * 3 + 3];
                let p = out.positions[v];
                let d = ((p[0] as f64 - b[0] as f64).powi(2) + (p[1] as f64 - b[1] as f64).powi(2) + (p[2] as f64 - b[2] as f64).powi(2)).sqrt();
                if d > fw {
                    fw = d;
                }
                if d > worst {
                    worst = d;
                    worst_at = (frame, v);
                }
            }
            per_frame.push(fw);
            for c in 0..8 {
                for k in 0..3 {
                    worst_box = worst_box.max((out.bound_box[c][k] as f64 - bbox[i * 24 + c * 3 + k] as f64).abs());
                }
            }
            normals.corner_normals(&out.positions, &mut nwork, &mut corner).unwrap();
            for (l, n) in corner.iter().enumerate() {
                let b = &nrm[(i * nl + l) * 3..(i * nl + l) * 3 + 3];
                let d = (*n - DVec3::new(b[0] as f64, b[1] as f64, b[2] as f64)).length();
                if d > 1e-4 {
                    normal_off.push((frame, l, d));
                }
                worst_normal = worst_normal.max(d);
            }
        }
        eprintln!(
            "{name}: {nv} vertices, {} groups, {} shape keys; read {read:.3} s, built {built:.3} s",
            mesh.vertex_groups.len(),
            spec.keys.as_ref().map_or(0, |k| k.blocks.len())
        );
        eprintln!(
            "  {nk} frames: positions within {worst:.3e} m (frame {}, vertex {}), per frame {:?}; bound_box within {worst_box:.2e}; corner normals within {worst_normal:.2e}",
            worst_at.0,
            worst_at.1,
            per_frame.iter().map(|d| format!("{d:.1e}")).collect::<Vec<_>>()
        );
        if !normal_off.is_empty() {
            let mut faces: Vec<usize> = normal_off
                .iter()
                .map(|&(_, l, _)| mesh.face_offsets.partition_point(|&o| o as usize <= l) - 1)
                .collect();
            faces.sort_unstable();
            faces.dedup();
            eprintln!(
                "  corner normals off by more than 1e-4: {} ({} by more than 1e-2) of {} (corner, frame) on {} faces, first {:?}",
                normal_off.len(),
                normal_off.iter().filter(|o| o.2 > 1e-2).count(),
                nl * nk,
                faces.len(),
                &normal_off[..normal_off.len().min(6)]
            );
        }
        // the same frames through `SceneSkin` (the evaluator's frames, in parallel): Blender's within the same
        let scene_skin = mkr_rig::skin::SceneSkin::new(&scene, &layout, name, &mesh).unwrap();
        let through = std::sync::Mutex::new(0.0f64);
        scene_skin
            .deform_frames(&frames, |i, ev| {
                let mut d = 0.0f64;
                for (v, p) in ev.positions.iter().enumerate() {
                    for k in 0..3 {
                        d = d.max((p[k] as f64 - pos[(i * nv + v) * 3 + k] as f64).abs());
                    }
                }
                let mut t = through.lock().unwrap();
                *t = t.max(d);
                Ok(())
            })
            .unwrap();
        let through = through.into_inner().unwrap();
        eprintln!("  through SceneSkin::deform_frames: within {through:.2e} per coordinate");
        assert!(through <= 1e-4);
        // one frame on one core
        let (keys, world, arms) = inputs(truth.frame_index(fr.frames[nk / 2]).unwrap());
        let reps = 30;
        let t = Instant::now();
        for _ in 0..reps {
            skin.deform(&keys, &world, |a| (arms[a].0, &arms[a].1[..]), &mut work, &mut out).unwrap();
        }
        let one = t.elapsed().as_secs_f64() / reps as f64;
        // every truth frame, in parallel (inputs from the truth dump included)
        let t = Instant::now();
        let n = truth.frames.len();
        (0..n).into_par_iter().for_each_init(
            || (skin.work(), skin.evaluated()),
            |(w, o): &mut (_, Evaluated), f| {
                let (keys, world, arms) = inputs(f);
                skin.deform(&keys, &world, |a| (arms[a].0, &arms[a].1[..]), w, o).unwrap();
            },
        );
        let all = t.elapsed().as_secs_f64();
        eprintln!("  one frame on one core {:.2} ms; all {n} frames on {} threads {all:.2} s", one * 1e3, rayon::current_num_threads());
        assert!(worst <= 1e-4 && worst_box <= 1e-5, "{name}");
    }
}

/// The BVH over the bench's largest deformed mesh: build, a thousand `find_nearest` and a thousand `ray_cast`.
#[cfg(feature = "truth")]
#[test]
#[ignore]
fn bench_bvh() {
    use std::time::Instant;
    let root = PathBuf::from(std::env::var("HOME").unwrap()).join("mk-scratch/native/skin/bench");
    let largest = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("mesh_"))
        .max_by_key(|p| std::fs::metadata(p.join("mesh.bin")).unwrap().len())
        .unwrap();
    let mesh = Mesh::read(largest).unwrap();
    let verts: Vec<DVec3> = mesh.positions.iter().map(|p| DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)).collect();
    let t = Instant::now();
    let tree = Bvh::from_polygons(&verts, &mesh.face_offsets, &mesh.corner_verts).unwrap();
    let build = t.elapsed().as_secs_f64();
    let (lo, hi) = verts.iter().fold((DVec3::splat(f64::MAX), DVec3::splat(f64::MIN)), |(a, b), p| (a.min(*p), b.max(*p)));
    // seeded points round the mesh (a small LCG: no dependency)
    let mut s = 0x2545F4914F6CDD1Du64;
    let mut r = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let pts: Vec<DVec3> = (0..1000).map(|_| lo + (hi - lo) * DVec3::new(r() * 1.4 - 0.2, r() * 1.4 - 0.2, r() * 1.4 - 0.2)).collect();
    let dirs: Vec<DVec3> = (0..1000).map(|_| DVec3::new(r() - 0.5, r() - 0.5, r() - 0.5)).collect();
    let t = Instant::now();
    let near = pts.iter().filter(|p| tree.find_nearest(**p, f64::INFINITY).is_some()).count();
    let tn = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let hits = pts.iter().zip(&dirs).filter(|(p, d)| tree.ray_cast(**p, **d, f64::INFINITY).is_some()).count();
    let tr = t.elapsed().as_secs_f64();
    eprintln!(
        "bvh: {} triangles built in {:.1} ms; 1000 find_nearest {:.2} ms ({near} found); 1000 ray_cast {:.2} ms ({hits} hits)",
        tree.triangle_count(),
        build * 1e3,
        tn * 1e3,
        tr * 1e3
    );
}

/// Bit for bit against Blender's `to_mesh` positions of a scene's bending meshes on its fit frames, the inputs (pose
/// matrices, world matrices, shape key values) from a truth dump of the same file: the share of vertices whose three
/// coordinates are Blender's bits, the largest difference, and the CPU seconds of the deforms (one thread).
/// `SKIN_BITS=NAME:BEND_DIR:SCENE_DIR:TRUTH_DIR[,...]` (default: the bench's, `~/mk-scratch/native/cache/bend/bench`).
#[cfg(feature = "truth")]
#[test]
#[ignore]
fn bend_bits() {
    use mkr_rig::scene::Scene;
    use mkr_rig::truth::Truth;
    use std::time::Instant;

    #[derive(Deserialize)]
    struct Frames {
        frames: Vec<f64>,
        objects: Vec<String>,
    }
    let root = PathBuf::from(std::env::var("HOME").unwrap()).join("mk-scratch/native");
    let sets = std::env::var("SKIN_BITS").unwrap_or_else(|_| {
        let r = root.display();
        format!("bench:{r}/cache/bend/bench:{r}/scenes/bench13:{r}/truth/bench13")
    });
    for set in sets.split(',') {
        let p: Vec<&str> = set.split(':').collect();
        let (name, bend, scene, truth) = (p[0], PathBuf::from(p[1]), p[2], p[3]);
        let scene = Scene::read(scene).unwrap();
        let truth = Truth::read(truth).unwrap();
        let fr: Frames = serde_json::from_str(&common::read_to_string(bend.join("frames.json")).unwrap()).unwrap();
        let m = |a: &[f32]| mat4_rows(&std::array::from_fn(|i| a[i] as f64));
        let (mut all_v, mut all_eq, mut cpu, mut worst) = (0usize, 0usize, 0.0f64, 0.0f64);
        eprintln!("{name}: {} meshes x {} frames", fr.objects.len(), fr.frames.len());
        for obj in &fr.objects {
            let mesh = Mesh::read(bend.join(format!("mesh_{obj}"))).unwrap();
            let spec = Spec::from_scene(&scene, obj).unwrap();
            let skin = Skin::new(&mesh, &spec).unwrap();
            let pos: Vec<f32> = common::read(bend.join(format!("blender_{obj}.positions.f32")))
                .unwrap()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let nv = mesh.vertex_count();
            let key = scene.shape_keys_of(scene.object(obj).unwrap()).unwrap().map(|k| (k, truth.shape_key(&k.name).unwrap()));
            let (mut work, mut out) = (skin.work(), skin.evaluated_local());
            let (mut eq, mut d) = (0usize, 0.0f64);
            for (i, &frame) in fr.frames.iter().enumerate() {
                let f = truth.frame_index(frame).unwrap();
                let keys: Vec<f64> = match key {
                    Some((k, t)) => k
                        .blocks
                        .iter()
                        .map(|b| t.values.frame(f)[t.blocks.iter().position(|n| n == &b.name).unwrap()] as f64)
                        .collect(),
                    None => Vec::new(),
                };
                let world = m(truth.matrix_world(obj, f).unwrap());
                let arms: Vec<(DMat4, Vec<DMat4>)> = spec
                    .armatures
                    .iter()
                    .map(|a| {
                        let bones = a.bones.iter().map(|b| m(truth.bone_matrix(&a.object, &b.name, f).unwrap())).collect();
                        (m(truth.matrix_world(&a.object, f).unwrap()), bones)
                    })
                    .collect();
                let t = Instant::now();
                skin.deform(&keys, &world, |a| (arms[a].0, &arms[a].1[..]), &mut work, &mut out).unwrap();
                cpu += t.elapsed().as_secs_f64();
                for (v, p) in out.positions.iter().enumerate() {
                    let b = &pos[(i * nv + v) * 3..(i * nv + v) * 3 + 3];
                    if p[0].to_bits() == b[0].to_bits() && p[1].to_bits() == b[1].to_bits() && p[2].to_bits() == b[2].to_bits() {
                        eq += 1;
                    }
                    for k in 0..3 {
                        d = d.max((p[k] as f64 - b[k] as f64).abs());
                    }
                }
            }
            let n = nv * fr.frames.len();
            eprintln!("  {obj:24} {nv:7} vertices: {:7.3} % bit-equal, largest {d:.2e}", 100.0 * eq as f64 / n as f64);
            all_v += n;
            all_eq += eq;
            worst = worst.max(d);
        }
        eprintln!(
            "{name}: {:.4} % of {all_v} vertex-frames bit-equal, largest {worst:.2e} m; deforms {cpu:.3} CPU s",
            100.0 * all_eq as f64 / all_v as f64
        );
    }
}
