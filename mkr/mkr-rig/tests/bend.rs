//! The bend fit against mkmmd/core/bend.py's numpy (cases in tests/data/bend, written by its `cases.py`): a seeded
//! synthetic mesh (open and closed fans, sharp edges, flat faces, faces wound the other way, an edge of three faces)
//! and a crop of the girl base's body with Blender's corner normals. The fans and every integer choice identical, alpha
//! and beta and the rebuilt normals within 1e-7 (numpy's `arccos` and ours differ by an ulp; near 1 that is 1e-8 of an
//! angle). `real_crops` runs the crops of a project's meshes kept outside the repository (`$MK_TRUTHDATA/bend`,
//! `cases.py --real`).

#![cfg(feature = "bend")]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use mkr_rig::bend::{Fit, Shape, Tables, Topology, fans, normals};
use mkr_rig::math::DVec3;
use serde::Deserialize;

#[derive(Deserialize)]
struct Spec {
    offset: usize,
    dtype: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct Doc {
    vertices: usize,
    arrays: HashMap<String, Spec>,
}

struct Case {
    doc: Doc,
    bin: Vec<u8>,
}

impl Case {
    fn read(dir: &Path, name: &str) -> Case {
        let doc: Doc = serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.json"))).unwrap()).unwrap();
        Case { doc, bin: std::fs::read(dir.join(format!("{name}.bin"))).unwrap() }
    }
    fn spec(&self, k: &str) -> &Spec {
        self.doc.arrays.get(k).unwrap_or_else(|| panic!("no array {k}"))
    }
    fn f64s(&self, k: &str) -> Vec<f64> {
        let s = self.spec(k);
        let n: usize = s.shape.iter().product();
        let b = &self.bin[s.offset..];
        match s.dtype.as_str() {
            "<f8" => (0..n).map(|i| f64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap())).collect(),
            "<f4" => (0..n).map(|i| f32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as f64).collect(),
            d => panic!("{k}: {d}"),
        }
    }
    fn u32s(&self, k: &str) -> Vec<u32> {
        let s = self.spec(k);
        let n: usize = s.shape.iter().product();
        let b = &self.bin[s.offset..];
        match s.dtype.as_str() {
            "<u4" => (0..n).map(|i| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap())).collect(),
            "|u1" => b[..n].iter().map(|&x| x as u32).collect(),
            d => panic!("{k}: {d}"),
        }
    }
    fn bools(&self, k: &str) -> Vec<bool> {
        self.u32s(k).iter().map(|&x| x != 0).collect()
    }
    fn vecs(&self, k: &str) -> Vec<DVec3> {
        self.f64s(k).chunks_exact(3).map(|c| DVec3::new(c[0], c[1], c[2])).collect()
    }
    fn fit(&self, p: &str) -> Fit {
        let fan = self.u32s(&format!("{p}edge_fan"));
        let mut edge_offsets = vec![0u32; self.u32s(&format!("{p}vertex")).len() + 1];
        for &f in &fan {
            edge_offsets[f as usize + 1] += 1;
        }
        for i in 1..edge_offsets.len() {
            edge_offsets[i] += edge_offsets[i - 1];
        }
        Fit {
            vertex: self.u32s(&format!("{p}vertex")),
            reference: self.u32s(&format!("{p}ref")),
            other: self.u32s(&format!("{p}other")),
            edge_offsets,
            edge_far: self.u32s(&format!("{p}edge_far")),
            alpha: self.f64s(&format!("{p}alpha")),
            beta: self.f64s(&format!("{p}beta")),
        }
    }
}

fn close(name: &str, what: &str, a: &[f64], b: &[f64], tol: f64) {
    assert_eq!(a.len(), b.len(), "{name} {what}: lengths");
    let worst = a
        .iter()
        .zip(b)
        .map(|(x, y)| if x.is_nan() && y.is_nan() { 0.0 } else { (x - y).abs() })
        .fold(0.0f64, |m, d| if d > m || d.is_nan() { d } else { m });
    assert!(worst <= tol, "{name} {what}: {worst:e} off");
}

fn same_fit(name: &str, got: &Fit, want: &Fit) {
    assert_eq!(got.vertex, want.vertex, "{name}: fan vertices");
    assert_eq!(got.edge_offsets, want.edge_offsets, "{name}: fan edges");
    assert_eq!(got.edge_far, want.edge_far, "{name}: fan edges' far ends");
    let refs = got.reference.iter().zip(&want.reference).filter(|(a, b)| a != b).count();
    let others = got.other.iter().zip(&want.other).filter(|(a, b)| a != b).count();
    assert_eq!((refs, others), (0, 0), "{name}: fans with another reference / other edge");
    close(name, "alpha", &got.alpha, &want.alpha, 1e-7);
    // a corner whose normal is its fan's normal (alpha 0 but for roundings) has no angle round it: its beta is the
    // arctangent of two roundings and may land a turn apart; under 1e-6 of alpha it moves the normal less than that
    let live = |f: &Fit| {
        f.beta.iter().zip(&f.alpha).zip(&want.alpha).map(|((&b, &a), &w)| if a.abs().max(w.abs()) < 1e-6 { 0.0 } else { b }).collect::<Vec<_>>()
    };
    close(name, "beta", &live(got), &live(want), 1e-7);
}

fn check(dir: &Path, name: &str) {
    let c = Case::read(dir, name);
    let cv = c.u32s("cv");
    let (start, tot) = (c.u32s("start"), c.u32s("tot"));
    let cpoly: Vec<u32> = tot.iter().enumerate().flat_map(|(f, &t)| std::iter::repeat_n(f as u32, t as usize)).collect();
    let ce = c.u32s("ce");
    let fs = fans(&cv, &cpoly, &ce, &start, &tot, &c.bools("sharp"), &c.bools("smooth"));
    assert_eq!(fs.fan, c.u32s("fan"), "{name}: fans");
    assert_eq!(fs.smooth_edge, c.bools("smooth_edge"), "{name}: smooth edges");
    assert_eq!((fs.next.clone(), fs.prev.clone()), (c.u32s("next"), c.u32s("prev")), "{name}: next, prev");
    let mut face_offsets = start.clone();
    face_offsets.push(cv.len() as u32);
    let topo = Topology::new(c.doc.vertices, &cv, &ce, &face_offsets, fs);
    let (rest, rest_cn) = (c.vecs("rest"), c.vecs("rest_cn"));
    let (sp, sn) = (c.vecs("shape_positions"), c.vecs("shape_normals"));
    let (nv, nl) = (rest.len(), rest_cn.len());
    let k = sp.len() / nv;
    let shapes: Vec<Shape> =
        (0..k).map(|i| Shape { positions: &sp[i * nv..(i + 1) * nv], normals: &sn[i * nl..(i + 1) * nl] }).collect();
    let fit = topo.fit(&rest, &rest_cn, &shapes, None);
    same_fit(name, &fit, &c.fit("fit_"));
    let (pr, po) = (c.u32s("prior_ref"), c.u32s("prior_other"));
    same_fit(&format!("{name} (prior)"), &topo.fit(&rest, &rest_cn, &shapes, Some((&pr, &po))), &c.fit("prior_fit_"));

    // the rebuild: the bake's arrays (a baked vertex per corner) and per corner on Blender's vertices
    let want = c.f64s("normals");
    let tris: Vec<[u32; 3]> = c.u32s("tris").chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let corners: Vec<[u32; 3]> = c.u32s("tables_corners_items").chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
    let (center, reference, other) = (c.u32s("tables_center"), c.u32s("tables_ref"), c.u32s("tables_other"));
    let (co, eo, ei, fo, fi) = (
        c.u32s("tables_corners_offsets"),
        c.u32s("tables_edges_offsets"),
        c.u32s("tables_edges_items"),
        c.u32s("tables_faces_offsets"),
        c.u32s("tables_faces_items"),
    );
    let fan = c.u32s("fan");
    let t = Tables {
        fan: &fan,
        alpha: &fit.alpha,
        beta: &fit.beta,
        center: &center,
        reference: &reference,
        other: &other,
        corner_offsets: &co,
        corners: &corners,
        edge_offsets: &eo,
        edges: &ei,
        face_offsets: &fo,
        faces: &fi,
    };
    let flat = |v: Vec<DVec3>| v.iter().flat_map(|n| [n.x, n.y, n.z]).collect::<Vec<f64>>();
    close(name, "normals", &flat(normals(&c.vecs("normals_positions"), &tris, &t)), &want, 1e-7);
    close(name, "corner normals", &flat(topo.corner_normals(&fit, &sp[(k - 1) * nv..])), &want, 1e-7);
}

fn data() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/bend")
}

#[test]
fn synthetic() {
    check(&data(), "synthetic_1");
}

#[test]
fn girl_crop() {
    check(&data(), "girl_body");
}

/// Crops of a project's meshes (`cases.py --real`), from `$MK_TRUTHDATA/bend`; skipped without it.
#[test]
fn real_crops() {
    let Some(root) = std::env::var_os("MK_TRUTHDATA") else {
        eprintln!("skipped: MK_TRUTHDATA is not set (the crops of a project's meshes are kept outside the repository)");
        return;
    };
    let dir = PathBuf::from(root).join("bend");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.unwrap().file_name().to_str()?.strip_suffix(".json").map(str::to_string))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "{}: no case", dir.display());
    for name in names {
        check(&dir, &name);
    }
}
