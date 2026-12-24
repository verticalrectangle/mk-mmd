//! Screen type: words drawn flat over the picture, each kept as its letters' shapes and the way they move
//! (`mk_build::fitgeo`), so a word that wobbles, tracks or orbits for hundreds of frames is one mesh and a few maps.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use glam::{DMat3, DMat4, DVec3};
use mk_build::fitgeo::{self, Attr, Drawn, TOL, Topology};
use mk_build::typed::{Shape, Word};
use mkr_rig::eval::{Evaluator, Scope};
use mkr_rig::scene::{Object, Owner, Scene};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::read::{entries, list};
use crate::surface;

/// A word that is drawn.
pub struct Fitted {
    pub record: fitgeo::Record,
    pub bytes: Vec<u8>,
    /// The material slots its geometries' are, in their order.
    pub slots: Vec<usize>,
}

/// An object drawn over the picture.
pub struct Typed<'a> {
    pub object: &'a Object,
    pub form: Form<'a>,
    /// Per material slot the first one with its material: that is the one drawn.
    pub first: Vec<usize>,
}

pub enum Form<'a> {
    /// A word, and what its materials read of a mesh.
    Word(&'a Arc<Word>, BTreeSet<String>),
    /// A mesh that keeps its shape (block type).
    Mesh(Box<surface::Drawn>),
}

/// The frames `[a, b)` of the bake an object of screen type is on.
pub fn window(o: &Object, frame0: i64, n: usize) -> [usize; 2] {
    let show = o.custom.0.get("mk_show").map(|v| v.to_json());
    let at = |i: usize, or: usize| match show.as_ref().and_then(|s| s[i].as_f64()) {
        Some(f) => (f as i64 - frame0).clamp(0, n as i64) as usize,
        None => or,
    };
    let a = at(0, 0);
    [a, at(1, n).max(a)]
}

/// Where a word is and what its numbers are on one frame.
struct Moment {
    world: DMat4,
    numbers: Vec<f32>,
    track: Option<[f64; 2]>,
}

/// Where a word's numbers come from.
struct Source {
    object: usize,
    /// Per number its slot, or what it always is.
    numbers: Vec<Result<usize, f32>>,
    follows: Option<usize>,
    window: [usize; 2],
}

/// The scene with what is typed enabled in viewports, when one that moves is not: a disabled object is not evaluated, it
/// stands where it was saved.
fn enabled(ev: &Evaluator, typed: &[Typed]) -> Option<Scene> {
    let moves = |o: &Object| {
        let owner = Owner { collection: "objects".into(), name: o.name.clone(), embedded: None };
        let keyed = |path: &str, lanes: usize| (0..lanes).any(|i| ev.anim().slot(&owner, path, i).is_some());
        o.parent.is_some() || !o.constraints.is_empty() || keyed("location", 3) || keyed("scale", 3) || keyed("rotation_euler", 3)
            || keyed("rotation_quaternion", 4) || keyed("rotation_axis_angle", 4)
    };
    typed.iter().any(|t| t.object.hide_viewport && moves(t.object)).then(|| {
        let mut doc = ev.scene().clone();
        for t in typed {
            if let Some(i) = doc.index_of::<Object>(&t.object.name) {
                Arc::make_mut(&mut doc.objects[i]).hide_viewport = false;
            }
        }
        doc
    })
}

/// Every word over its frames.
pub fn words(ev: &Evaluator, typed: &[Typed], frame0: i64, n: usize) -> Result<Vec<Fitted>> {
    match enabled(ev, typed) {
        Some(doc) => fitted(&Evaluator::new(&doc, false)?, typed, frame0, n),
        None => fitted(ev, typed, frame0, n),
    }
}

fn fitted(ev: &Evaluator, typed: &[Typed], frame0: i64, n: usize) -> Result<Vec<Fitted>> {
    let doc = ev.scene();
    let index = |name: &str| doc.index_of::<Object>(name).ok_or_else(|| anyhow!("no object '{name}'"));
    let mut scope = Scope::default();
    let sources: Vec<Source> = typed.iter().map(|t| {
        scope.objects.push(t.object.name.clone());
        let word = match &t.form {
            Form::Word(w, _) => Some(*w),
            Form::Mesh(_) => None,
        };
        let follows = word.and_then(|w| w.track()).map(|f| {
            scope.objects.push(f.to_owned());
            index(f)
        }).transpose()?;
        let numbers: Vec<Result<usize, f32>> = word.into_iter().flat_map(|w| w.values.iter().map(move |&(c, v)| (w, c, v))).map(|(w, c, v)| {
            let (owner, path) = crate::letters::channel(w, c);
            ev.anim().slot(&owner, &path, 0).ok_or(v)
        }).collect();
        scope.slots.extend(numbers.iter().flatten());
        Ok(Source { object: index(&t.object.name)?, numbers, follows, window: window(t.object, frame0, n) })
    }).collect::<Result<_>>()?;

    // every word's moments, a frame at a time
    let on: Vec<usize> = (0..n).filter(|k| sources.iter().any(|s| (s.window[0]..s.window[1]).contains(k))).collect();
    let cut = ev.cut(&scope)?;
    let moments: Vec<Vec<Option<Moment>>> = on.par_iter().with_min_len(32).map_init(
        || (ev.state(), ev.new_frame()),
        |(st, fr), &k| {
            ev.eval_cut(&cut, st, (frame0 + k as i64) as f64, fr)?;
            Ok(sources.iter().map(|s| (s.window[0]..s.window[1]).contains(&k).then(|| {
                let world = fr.matrix_world[s.object];
                Moment {
                    world,
                    numbers: s.numbers.iter().map(|n| match n {
                        Ok(slot) => fr.slots[*slot] as f32,
                        Err(v) => *v,
                    }).collect(),
                    track: s.follows.map(|f| {
                        let p = world.inverse().transform_point3(fr.matrix_world[f].w_axis.truncate());
                        [p.x, p.y]
                    }),
                }
            })).collect())
        },
    ).collect::<Result<_>>()?;

    typed.par_iter().enumerate().map(|(i, t)| {
        let mine = on.iter().zip(&moments).filter_map(|(&k, m)| Some((k, m[i].as_ref()?)));
        fit(t, mine, n).with_context(|| format!("screen type '{}'", t.object.name))
    }).collect()
}

/// Where the arrays of a word go while it is fitted, each on 16 bytes.
fn put(bytes: &mut Vec<u8>, b: &[u8]) -> usize {
    let at = bytes.len().next_multiple_of(16);
    bytes.resize(at, 0);
    bytes.extend_from_slice(b);
    at
}

fn fit<'m>(t: &Typed, moments: impl Iterator<Item = (usize, &'m Moment)>, n: usize) -> Result<Fitted> {
    let mut word = fitgeo::Word::new(n, TOL);
    let mut bytes: Vec<u8> = Vec::new();
    let mut put = |b: &[u8], _| put(&mut bytes, b);
    let mut same: Vec<usize> = Vec::new();
    let (mut p, mut nor) = (Vec::new(), Vec::new());
    match &t.form {
        Form::Mesh(d) => {
            let (geo, columns) = d.drawn();
            let attrs: Vec<Attr> = columns.iter().map(|&(key, comp, data)| Attr { key, comp, data }).collect();
            let mut last = None;
            for (k, m) in moments {
                if last == Some(m.world) {
                    same.push(k);
                    continue;
                }
                place(&geo.positions, &geo.normals, &(m.world * DOWN), &mut p, &mut nor);
                let topology = last.is_none().then(|| Topology {
                    tris: geo.triangles.clone(),
                    slots: geo.slots.iter().map(|s| s.map(|x| x as usize)).collect(),
                    src: geo.src.clone(),
                });
                word.add(k, &Drawn { p: &p, n: &nor, attrs: &attrs }, topology, &mut put)?;
                last = Some(m.world);
            }
        }
        Form::Word(w, reads) => {
            let mut last: Option<(Vec<u64>, DMat4, Shape)> = None;
            let mut columns: Vec<usize> = Vec::new();
            for (k, m) in moments {
                let mut v = w.at(&m.numbers);
                v.track = m.track;
                let key = w.key(&v);
                if last.as_ref().is_some_and(|l| l.0 == key && l.1 == m.world) {
                    same.push(k);
                    continue;
                }
                let shape = w.shape(&v);
                if !shape.tris.is_empty() {
                    if columns.is_empty() {
                        // a map asked for by no name is the one there is
                        columns = reads.iter().filter_map(|key| shape.columns.iter().position(|c| c.0 == key || (key == "uv:" && c.0.starts_with("uv:")))).collect();
                        columns.dedup();
                    }
                    place(&shape.co, &shape.normal, &m.world, &mut p, &mut nor);
                    let attrs: Vec<Attr> = columns.iter().map(|&c| &shape.columns[c]).map(|c| Attr { key: c.0, comp: c.1, data: &c.2 }).collect();
                    let alike = last.as_ref().is_some_and(|(_, _, s)| s.tris == shape.tris && s.slots == shape.slots && s.letter == shape.letter && s.copy == shape.copy);
                    let topology = (!alike).then(|| topology(&shape));
                    word.add(k, &Drawn { p: &p, n: &nor, attrs: &attrs }, topology, &mut put)?;
                }
                last = Some((key, m.world, shape));
            }
        }
    }
    word.done();
    let mut record = word.record(0);
    for k in same {
        // as on the frame before
        (record.frames[k], record.poses[k]) = (record.frames[k - 1], record.poses[k - 1]);
    }
    for s in record.geoms.iter_mut().flat_map(|g| &mut g.slots) {
        s[0] = t.first.get(s[0]).copied().unwrap_or(s[0]);
    }
    let slots: Vec<usize> = record.geoms.iter().flat_map(|g| g.slots.iter().map(|s| s[0])).collect::<BTreeSet<_>>().into_iter().collect();
    for s in record.geoms.iter_mut().flat_map(|g| &mut g.slots) {
        s[0] = slots.binary_search(&s[0]).expect("gathered above");
    }
    Ok(Fitted { record, bytes, slots })
}

/// From y up, as a drawn mesh's arrays are, to z up.
const DOWN: DMat4 = DMat4::from_cols_array(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]);

/// World positions and normals, y up.
fn place(co: &[[f32; 3]], normal: &[[f32; 3]], world: &DMat4, p: &mut Vec<[f32; 3]>, nor: &mut Vec<[f32; 3]>) {
    let up = |v: DVec3| DVec3::new(v.x, v.z, -v.y).as_vec3().to_array();
    let turn: DMat3 = DMat3::from_mat4(*world).inverse().transpose();
    p.clear();
    p.extend(co.iter().map(|c| up(world.transform_point3(DVec3::from(c.map(f64::from))))));
    nor.clear();
    nor.extend(normal.iter().map(|c| up((turn * DVec3::from(c.map(f64::from))).normalize_or_zero())));
}

/// The corners of a letter (of each of its copies) that are one point are one source vertex: faces hang together there.
fn topology(s: &Shape) -> Topology {
    let mut met: HashMap<([u32; 3], i32, i32), u32> = HashMap::with_capacity(s.co.len());
    let src = s.co.iter().enumerate().map(|(i, c)| {
        // -0 and 0 are one place
        let at = c.map(|x| (x + 0.0).to_bits());
        let of = |v: &[i32]| v.get(i).copied().unwrap_or(-1);
        let next = met.len() as u32;
        *met.entry((at, of(&s.letter), of(&s.copy))).or_insert(next)
    }).collect();
    Topology { tris: s.tris.clone(), slots: s.slots.iter().map(|s| s.map(|x| x as usize)).collect(), src }
}

/// The samples each look of the shot table and of the media asks of the screen pass: {shot or "medium <i>": {output: n}}.
pub fn look_samples(shots: &Value, medium: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    let named = list(shots).iter().map(|e| (e["name"].as_str().unwrap_or("").to_owned(), e))
        .chain(list(medium).iter().map(|e| (format!("medium {}", e["index"]), e)));
    for (name, e) in named {
        for (output, look) in entries(&e["styles"]) {
            for n in entries(look).filter_map(|(_, spec)| spec["samples"].as_f64()).filter(|n| *n != 0.0) {
                out.entry(name.clone()).or_insert_with(|| json!({}))[output] = (n as i64).into();
            }
        }
    }
    out
}

/// The screen pass's own document, its meshes still to come; `lut`: the looks' table.
pub fn document(outputs: &[(String, [u32; 2])], lut: &Value, display: &Value, shots: &Value, medium: &Value) -> Value {
    let cameras: Map<String, Value> = outputs.iter().map(|(name, size)| {
        let wide = f64::from(size[0]) / f64::from(size[1]);
        // over the page, looking down at it
        (name.clone(), json!({
            "type": "ORTHO", "ortho_scale": wide.max(1.0), "sensor_fit": "AUTO", "clip": [0.1, 100.0], "size": size,
            "matrix": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.0],
        }))
    }).collect();
    json!({
        "lut": {"file": "screen_lut.bin", "n": lut["n"], "lo": lut["lo"], "hi": lut["hi"]},
        "zero": lut["zero"], "floor": lut["floor"],
        "view": {"transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0, "curve": false, "display": display},
        "cameras": cameras,
        "pass": {
            "engine": "BLENDER_EEVEE_NEXT", "film_transparent": true, "lights": false, "world": "black", "motion_blur": false,
            "dither": 0.0, "compositing": false, "use_raytracing": false,
            "samples": {"default": 16, "looks": look_samples(shots, medium)},
        },
        "format": {"file_format": "PNG", "color_mode": "RGBA", "color_depth": 8, "alpha": "STRAIGHT"},
        "meshes": [], "left_out": [],
    })
}

/// The words' rows at the end of bake.bin: whether each is there on a frame, and one matrix that is none (they lie in
/// the world as they are). Their places go into the records; the marks are of the rows that change with the frame.
pub fn rows(meshes: &mut [Value], bin: &mut Vec<f32>, n: usize) -> Result<Vec<Value>> {
    let mut marks = Vec::with_capacity(meshes.len());
    for m in meshes {
        let at = bin.len();
        bin.extend(list(&m["by_frame"]["frames"]).iter().map(|g| if g.as_i64().unwrap_or(-1) >= 0 { 1.0f32 } else { 0.0 }));
        ensure!(bin.len() == at + n, "screen type '{}' has other frames than the bake", m["name"]);
        bin.extend([1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        m["shown"] = at.into();
        m["matrix"] = json!({"offset": at + n, "frames": 1});
        marks.push(json!([at, 1]));
    }
    Ok(marks)
}
