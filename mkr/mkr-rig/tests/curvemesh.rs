#![cfg(feature = "curvemesh")]
//! Curve meshes against Blender's (tests/blender/curvemesh_cases.py), and against the bench's bake (ignored).

mod common;

use mkr_rig::curvemesh::*;
use mkr_rig::scene::CurveData;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Case {
    name: String,
    curve: CurveData,
    points: Vec<[f64; 4]>,
    bevel_depth: f64,
    vertices: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
    materials: Vec<u32>,
    /// The evaluated object's `bound_box`: min and max.
    #[serde(default)]
    bound_box: Option<[[f64; 3]; 2]>,
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

/// The cases' folder (`CURVEMESH_CASES` names another, for a probe of Blender's).
fn data() -> std::path::PathBuf {
    std::env::var_os("CURVEMESH_CASES")
        .map(Into::into)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/curvemesh"))
}

fn families() -> Vec<(String, Vec<Case>)> {
    let mut out: Vec<_> = common::read_dir(data())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            let f: File = serde_json::from_slice(&common::read(&p).unwrap()).unwrap();
            (p.file_stem().unwrap().to_string_lossy().into_owned(), f.cases)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn worst(a: &[[f32; 3]], b: &[[f32; 3]], skip: &[bool]) -> (f64, usize) {
    let mut w = (0.0, 0);
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if skip.get(i).copied().unwrap_or(false) {
            continue;
        }
        for k in 0..3 {
            let d = (x[k] as f64 - y[k] as f64).abs();
            if d > w.0 {
                w = (d, i);
            }
        }
    }
    w
}

/// Vertices at a fold: a face around them faces away from Blender's vertex normal. Their normal is a near-cancelling
/// sum, where Blender's float32 face normals (Newell's sums at the vertices' coordinates) are noise-dominated.
fn folds(c: &Case) -> Vec<bool> {
    let p = |i: u32| c.vertices[i as usize].map(|x| x as f64);
    let mut out = vec![false; c.vertices.len()];
    for t in &c.triangles {
        let (a, b, d) = (p(t[0]), p(t[1]), p(t[2]));
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [d[0] - a[0], d[1] - a[1], d[2] - a[2]]);
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for &i in t {
            let vn = c.normals[i as usize];
            if n[0] * vn[0] as f64 + n[1] * vn[1] as f64 + n[2] * vn[2] as f64 <= 0.0 {
                out[i as usize] = true;
            }
        }
    }
    out
}

/// Positions within 2e-5 of Blender's, normals within 1e-4 (1e-3 at a fold, see `folds`), the same triangles (a
/// cap whose sweep met a tie in heights may be triangulated otherwise: counted, not failed).
#[test]
fn cases() {
    let mut failures = Vec::new();
    let (mut count, mut tied, mut fold_count, mut bounds) = (0, Vec::new(), 0, 0.0f64);
    for (family, cases) in families() {
        let (mut wp, mut wn, mut wf) = ((0.0, String::new()), (0.0, String::new()), (0.0, String::new()));
        for c in &cases {
            count += 1;
            let tube = Tube::new(&c.curve).unwrap_or_else(|e| panic!("{family}/{}: {e:#}", c.name));
            let mut work = tube.work();
            let mut pos = vec![[0.0f32; 3]; tube.max_vertices()];
            let mut nor = vec![[0.0f32; 3]; tube.max_vertices()];
            let mut tri = vec![[0u32; 3]; tube.max_triangles()];
            let shape = tube.eval(&c.points, c.bevel_depth, &mut work, &mut pos, &mut nor, &mut tri).unwrap();
            let id = format!("{family}/{}", c.name);
            // the positions alone (a box of the mesh) are eval's
            let mut alone = vec![[0.0f32; 3]; tube.max_vertices()];
            let nv = tube.positions(&c.points, c.bevel_depth, &mut work, &mut alone).unwrap();
            if nv != shape.vertices || alone[..nv] != pos[..nv] {
                failures.push(format!("{family}/{}: positions() is not eval's", c.name));
            }
            if shape.vertices != c.vertices.len() || shape.triangles != c.triangles.len() {
                failures.push(format!("{id}: {} vertices {} triangles, Blender {} and {}", shape.vertices,
                    shape.triangles, c.vertices.len(), c.triangles.len()));
                continue;
            }
            let fold = folds(c);
            fold_count += fold.iter().filter(|&&f| f).count();
            let smooth: Vec<bool> = fold.iter().map(|f| !f).collect();
            let (dp, vp) = worst(&pos[..shape.vertices], &c.vertices, &[]);
            let (dn, vn) = worst(&nor[..shape.vertices], &c.normals, &fold);
            let (df, vf) = worst(&nor[..shape.vertices], &c.normals, &smooth);
            for (w, d, v) in [(&mut wp, dp, vp), (&mut wn, dn, vn), (&mut wf, df, vf)] {
                if d > w.0 {
                    *w = (d, format!("{} vertex {v}", c.name));
                }
            }
            if dp > 2e-5 {
                failures.push(format!("{id}: position {dp:.3e} at vertex {vp}"));
            }
            if dn > 1e-4 {
                failures.push(format!("{id}: normal {dn:.3e} at vertex {vn}"));
            }
            if df > 1e-3 {
                failures.push(format!("{id}: normal at a fold {df:.3e} at vertex {vf}"));
            }
            if let Some(t) = (0..shape.triangles).find(|&t| tri[t] != c.triangles[t]) {
                if t < shape.cap_triangles && shape.ties > 0 && tri[shape.cap_triangles..shape.triangles]
                    == c.triangles[shape.cap_triangles..]
                {
                    tied.push(id.clone());
                } else {
                    failures.push(format!("{id}: triangle {t} {:?}, Blender {:?}", tri[t], c.triangles[t]));
                }
            }
            if c.materials.iter().any(|&m| m != tube.material()) {
                failures.push(format!("{id}: material {}, Blender {:?}", tube.material(), c.materials));
            }
            if let Some([lo, hi]) = c.bound_box {
                let (a, b) = tube.bounds(&c.points).unwrap();
                let d = (0..3).map(|i| (a[i] - lo[i]).abs().max((b[i] - hi[i]).abs())).fold(0.0, f64::max);
                if d > 2e-6 {
                    failures.push(format!("{id}: bounds {a:?} {b:?}, Blender {lo:?} {hi:?}"));
                }
                bounds = bounds.max(d);
            }
        }
        println!("{family}: {} cases, worst position {:.2e} ({}), normal {:.2e} ({}), at a fold {:.2e} ({})",
            cases.len(), wp.0, wp.1, wn.0, wn.1, wf.0, wf.1);
    }
    println!("{count} cases, {fold_count} vertices at a fold; caps triangulated otherwise at a tie: {tied:?}; \
        bounds within {bounds:.1e}");
    assert!(count > 0, "{count} cases");
    assert!(tied.len() <= 2, "{} caps differ at a tie: {tied:?}", tied.len());
    assert!(failures.is_empty(), "{} failures:\n{}", failures.len(), failures.join("\n"));
}

/// Settings the module does not implement are an `Err` naming them.
#[test]
fn unsupported() {
    let (_, cases) = families().into_iter().find(|f| f.0 == "poly").unwrap();
    let base = &cases[0].curve;
    let set = |key: &str, v: serde_json::Value| {
        let mut c = base.clone();
        c.props.0.insert(key.into(), v);
        c
    };
    for (key, v, word) in [
        ("bevel_mode", "PROFILE".into(), "bevel_mode"),
        ("extrude", 0.1.into(), "extrude"),
        ("offset", 0.1.into(), "offset"),
        ("dimensions", "2D".into(), "dimensions"),
        ("twist_mode", "TANGENT".into(), "twist_mode"),
        ("fill_mode", "HALF".into(), "fill_mode"),
        ("bevel_factor_end", 0.5.into(), "bevel_factor_end"),
        ("taper_object", serde_json::json!({"id_type": "OBJECT", "name": "t"}), "taper_object"),
    ] {
        let e = Tube::new(&set(key, v)).unwrap_err().to_string();
        assert!(e.contains(word), "{key}: {e}");
    }
    let mut c = base.clone();
    c.splines[0].kind = "BEZIER".into();
    assert!(Tube::new(&c).unwrap_err().to_string().contains("BEZIER"));
    let mut c = set("use_fill_caps", true.into());
    c.splines.push(c.splines[0].clone());
    assert!(Tube::new(&c).unwrap_err().to_string().contains("several open splines"));
    let tube = Tube::new(base).unwrap();
    let mut work = tube.work();
    let (mut p, mut n, mut t) =
        (vec![[0.0; 3]; tube.max_vertices()], vec![[0.0; 3]; tube.max_vertices()], vec![[0; 3]; tube.max_triangles()]);
    let e = tube.eval(&cases[0].points, 0.0, &mut work, &mut p, &mut n, &mut t).unwrap_err().to_string();
    assert!(e.contains("bevel_depth"), "{e}");
}

/// The bench (`#[ignore]`; `--features curvemesh,truth`): each by-frame curve of the bench's bake, its control points
/// from Blender's truth dump on every frame it shows, through `Tube` against the geometry the bake holds in lit.bin
/// for that frame (object space, glTF's axes).
#[cfg(feature = "truth")]
mod bench {
    use super::*;
    use mkr_rig::scene::{Generic, Interp, Scene};
    use mkr_rig::truth::Truth;
    use rayon::prelude::*;
    use std::io::{Read, Seek, SeekFrom};
    use std::path::PathBuf;
    use std::time::Instant;

    fn home(p: &str) -> PathBuf {
        Path::new(&std::env::var("HOME").unwrap()).join(p)
    }

    /// The bench's bake folder (the one `*.bake` of its build folder).
    fn bake_dir() -> PathBuf {
        let build = home("mk-scratch/perf/bench13/proj/build");
        common::read_dir(&build)
            .unwrap()
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "bake"))
            .unwrap()
    }

    /// A curve datablock's `bevel_depth` on an integer frame (its keys: linear or constant, constant outside).
    fn depth_at(scene: &Scene, curve: &CurveData, frame: f64) -> f64 {
        let Some(fc) = scene
            .anim_of("curves", &curve.name, None)
            .and_then(|a| a.action.as_ref())
            .and_then(|a| scene.action(a).ok())
            .and_then(|a| a.fcurves.iter().map(|&i| &scene.fcurves[i]).find(|f| f.data_path == "bevel_depth"))
        else {
            return curve.f64("bevel_depth").unwrap();
        };
        let k = scene.curve_keys(fc);
        let n = k.len();
        if frame <= k.frame[0] as f64 {
            return k.value[0] as f64;
        }
        if frame >= k.frame[n - 1] as f64 {
            return k.value[n - 1] as f64;
        }
        let i = k.frame.partition_point(|&f| (f as f64) <= frame) - 1;
        let (f0, f1, v0, v1) = (k.frame[i] as f64, k.frame[i + 1] as f64, k.value[i] as f64, k.value[i + 1] as f64);
        match Interp::from_code(k.interp[i]).unwrap() {
            Interp::Constant => v0,
            Interp::Linear => v0 + (v1 - v0) * (frame - f0) / (f1 - f0),
            other => panic!("{}: bevel_depth key {other:?}", curve.name),
        }
    }

    struct Geom {
        position: Vec<[f32; 3]>,
        normal: Vec<[f32; 3]>,
        triangles: Vec<[u32; 3]>,
    }

    fn read_f32(file: &mut std::fs::File, at: u64, n: usize) -> Vec<f32> {
        let mut buf = vec![0u8; 4 * n];
        file.seek(SeekFrom::Start(at)).unwrap();
        file.read_exact(&mut buf).unwrap();
        buf.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    struct Curve {
        object: String,
        tube: Tube,
        data: CurveData,
        /// Per bake frame its geometry, -1 hidden.
        frames: Vec<i64>,
        geoms: Vec<Geom>,
    }

    fn curves(scene: &Scene) -> (f64, usize, Vec<Curve>) {
        let bake = bake_dir();
        let doc: serde_json::Value = serde_json::from_slice(&common::read(bake.join("bake.json")).unwrap()).unwrap();
        let frame0 = doc["frame0"].as_f64().unwrap();
        let n = doc["frames"].as_u64().unwrap() as usize;
        let mut lit = std::fs::File::open(bake.join("lit.bin")).unwrap();
        let mut out = Vec::new();
        for m in doc["lit"]["meshes"].as_array().unwrap() {
            let Some(bf) = m.get("by_frame").filter(|b| !b.is_null()) else { continue };
            let name = m["name"].as_str().unwrap();
            let ob = scene.object(name).unwrap();
            if ob.kind != "CURVE" {
                continue;
            }
            let data = scene.curve(ob.data.as_deref().unwrap()).unwrap().clone();
            let geoms = bf["geoms"]
                .as_array()
                .unwrap()
                .iter()
                .map(|g| {
                    let nv = g["vertices"].as_u64().unwrap() as usize;
                    let at = |k: &str| g["attributes"][k]["offset"].as_u64().unwrap();
                    let v3 = |v: Vec<f32>| v.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect::<Vec<_>>();
                    let nt = g["triangles"]["count"].as_u64().unwrap() as usize;
                    let t = read_f32(&mut lit, g["triangles"]["offset"].as_u64().unwrap(), 3 * nt);
                    Geom {
                        position: v3(read_f32(&mut lit, at("position"), 3 * nv)),
                        normal: v3(read_f32(&mut lit, at("normal"), 3 * nv)),
                        triangles: t.chunks_exact(3).map(|c| [c[0].to_bits(), c[1].to_bits(), c[2].to_bits()]).collect(),
                    }
                })
                .collect();
            let frames = bf["frames"].as_array().unwrap().iter().map(|f| f.as_i64().unwrap()).collect();
            out.push(Curve { object: name.to_string(), tube: Tube::new(&data).unwrap(), data, frames, geoms });
        }
        (frame0, n, out)
    }

    fn points(truth: &Truth, object: &str, f: usize) -> Vec<[f64; 4]> {
        truth.curve_points(object, f).unwrap().chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]].map(|x| x as f64)).collect()
    }

    /// Blender's axes to glTF's.
    fn gl(p: [f32; 3]) -> [f32; 3] {
        [p[0], p[2], -p[1]]
    }

    #[derive(Default, Clone)]
    struct Worst {
        frames: usize,
        position: (f64, String),
        /// The worst position difference in units in the last place of the vertex's largest coordinate (float32).
        ulps: (f64, String),
        normal: (f64, String),
        fold: (f64, String),
        folds: usize,
        triangles: Vec<String>,
        ties: usize,
    }

    fn keep(w: &mut (f64, String), d: f64, what: impl FnOnce() -> String) {
        if d > w.0 {
            *w = (d, what());
        }
    }

    #[test]
    #[ignore]
    fn bench13() {
        let t0 = Instant::now();
        let scene = Scene::read(home("mk-scratch/native/scenes/bench13")).unwrap();
        let truth = Truth::read(home("mk-scratch/native/truth/bench13")).unwrap();
        let (frame0, n, curves) = curves(&scene);
        println!("{} curves, {n} frames; read in {:.1} s", curves.len(), t0.elapsed().as_secs_f64());
        assert_eq!(curves.len(), 21);
        let mut all = Vec::new();
        for c in &curves {
            let shown: Vec<usize> = (0..n).filter(|&k| c.frames[k] >= 0).collect();
            let worst = shown
                .par_iter()
                .map_init(
                    || {
                        let t = &c.tube;
                        (t.work(), vec![[0f32; 3]; t.max_vertices()], vec![[0f32; 3]; t.max_vertices()],
                            vec![[0u32; 3]; t.max_triangles()])
                    },
                    |(work, pos, nor, tri), &k| {
                        let frame = frame0 + k as f64;
                        let fi = truth.frame_index(frame).unwrap();
                        let g = &c.geoms[c.frames[k] as usize];
                        let depth = depth_at(&scene, &c.data, frame);
                        let s = c.tube.eval(&points(&truth, &c.object, fi), depth, work, pos, nor, tri).unwrap();
                        let mut w = Worst { frames: 1, ..Default::default() };
                        if s.vertices != g.position.len() || s.triangles != g.triangles.len() {
                            w.triangles.push(format!("frame {frame}: {} vertices {} triangles, Blender {} {}",
                                s.vertices, s.triangles, g.position.len(), g.triangles.len()));
                            return w;
                        }
                        // Folds: a triangle around the vertex faces away from Blender's normal.
                        let mut fold = vec![false; s.vertices];
                        for t in &g.triangles {
                            let p = t.map(|i| g.position[i as usize].map(|x| x as f64));
                            let (u, v) = ([0, 1, 2].map(|a| p[1][a] - p[0][a]), [0, 1, 2].map(|a| p[2][a] - p[0][a]));
                            let fn_ = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                            for &i in t {
                                let vn = g.normal[i as usize];
                                if (0..3).map(|a| fn_[a] * vn[a] as f64).sum::<f64>() <= 0.0 {
                                    fold[i as usize] = true;
                                }
                            }
                        }
                        w.folds = fold.iter().filter(|&&f| f).count();
                        for i in 0..s.vertices {
                            let (p, q) = (gl(pos[i]), g.position[i]);
                            let d = (0..3).map(|a| (p[a] as f64 - q[a] as f64).abs()).fold(0.0, f64::max);
                            keep(&mut w.position, d, || format!("frame {frame} vertex {i}"));
                            let big = q.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                            let ulp = (f32::from_bits(big.to_bits() + 1) - big) as f64;
                            keep(&mut w.ulps, d / ulp, || format!("frame {frame} vertex {i}, ulp {ulp:.1e}"));
                            let (p, q) = (gl(nor[i]), g.normal[i]);
                            let d = (0..3).map(|a| (p[a] as f64 - q[a] as f64).abs()).fold(0.0, f64::max);
                            keep(if fold[i] { &mut w.fold } else { &mut w.normal }, d, || format!("frame {frame} vertex {i}"));
                        }
                        if let Some(t) = (0..s.triangles).find(|&t| tri[t] != g.triangles[t]) {
                            if t < s.cap_triangles && s.ties > 0 && tri[s.cap_triangles..s.triangles] == g.triangles[s.cap_triangles..] {
                                w.ties += 1;
                            } else {
                                w.triangles.push(format!("frame {frame} triangle {t} {:?}, Blender {:?}", tri[t], g.triangles[t]));
                            }
                        }
                        w
                    },
                )
                .reduce(Worst::default, |mut a, b| {
                    a.frames += b.frames;
                    a.folds += b.folds;
                    a.ties += b.ties;
                    for (x, y) in [(&mut a.position, b.position), (&mut a.ulps, b.ulps), (&mut a.normal, b.normal),
                        (&mut a.fold, b.fold)]
                    {
                        if y.0 > x.0 {
                            *x = y;
                        }
                    }
                    a.triangles.extend(b.triangles);
                    a
                });
            println!("{:26} {:5} frames  position {:.2e} ({}; {:.1} ulp, {})  normal {:.2e} ({})  at a fold {:.2e} ({}; {} \
                vertex-frames)  triangles differ on {} frames{}  ties {}",
                c.object, worst.frames, worst.position.0, worst.position.1, worst.ulps.0, worst.ulps.1, worst.normal.0,
                worst.normal.1, worst.fold.0, worst.fold.1, worst.folds, worst.triangles.len(),
                worst.triangles.first().map(|s| format!(" ({s})")).unwrap_or_default(), worst.ties);
            all.push((c.object.clone(), worst));
        }
        // Blender computes in float32: an object 100 to 400 m from its origin carries a few units in the last place
        // of its coordinates (3.1e-5 at 400 m) in every vertex; a vertex agrees within 2e-5 or within 4 of those.
        let pos = all.iter().map(|(_, w)| w.position.0).fold(0.0, f64::max);
        let ulps = all.iter().filter(|(_, w)| w.position.0 > 2e-5).map(|(_, w)| w.ulps.0).fold(0.0, f64::max);
        let nor = all.iter().map(|(_, w)| w.normal.0).fold(0.0, f64::max);
        println!("worst position {pos:.2e} (over 2e-5: {ulps:.1} ulp at most), normal {nor:.2e}");
        assert!(ulps <= 4.0, "positions {pos:.3e}, {ulps:.1} ulp");
    }

    /// The time to evaluate every curve on every bake frame (12 cores, frames in parallel, the control points read
    /// first).
    #[test]
    #[ignore]
    fn bench13_time() {
        let scene = Scene::read(home("mk-scratch/native/scenes/bench13")).unwrap();
        let truth = Truth::read(home("mk-scratch/native/truth/bench13")).unwrap();
        let (frame0, n, curves) = curves(&scene);
        let input: Vec<Vec<(Vec<[f64; 4]>, f64)>> = (0..n)
            .map(|k| {
                let frame = frame0 + k as f64;
                let fi = truth.frame_index(frame).unwrap();
                curves.iter().map(|c| (points(&truth, &c.object, fi), depth_at(&scene, &c.data, frame))).collect()
            })
            .collect();
        for round in 0..3 {
            let t = Instant::now();
            let vertices: usize = input
                .par_iter()
                .map_init(
                    || {
                        curves
                            .iter()
                            .map(|c| {
                                let t = &c.tube;
                                (t.work(), vec![[0f32; 3]; t.max_vertices()], vec![[0f32; 3]; t.max_vertices()],
                                    vec![[0u32; 3]; t.max_triangles()])
                            })
                            .collect::<Vec<_>>()
                    },
                    |bufs, frame| {
                        let mut v = 0;
                        for (c, ((work, pos, nor, tri), (pts, depth))) in curves.iter().zip(bufs.iter_mut().zip(frame)) {
                            v += c.tube.eval(pts, *depth, work, pos, nor, tri).unwrap().vertices;
                        }
                        v
                    },
                )
                .sum();
            let s = t.elapsed().as_secs_f64();
            println!("round {round}: {} curves x {n} frames in {:.1} ms ({:.2} us a curve-frame, {vertices} vertices, {} threads)",
                curves.len(), s * 1e3, s * 1e6 / (n * curves.len()) as f64, rayon::current_num_threads());
        }
    }
}
