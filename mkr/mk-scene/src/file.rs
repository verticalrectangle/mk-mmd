//! The scene file read and written (docs/native_build.md, "The scene file"): `scene.json` and the key arrays, which the
//! renderer, `mkr-rig diff` and today's Python read. Grade A: a scene read and written is the same scene to the bit.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use mkr_rig::scene::{
    Action, AnimData, Armature, Camera, Collection, CurveData, FCurve, Light, Material, Mesh, NlaStrip, Object, Scene as Doc,
    SceneInfo, ShapeKeys, ViewLayer, World,
};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::amend::{Places, patched};
use crate::anim::{key_range, shows_flags};
use crate::graph::{each_strip, each_strip_mut};
use crate::scene::Scene;

/// `scene.json`, its keys in the dump's order.
#[derive(Serialize)]
struct Out<'a> {
    format: u32,
    blender: &'a str,
    file: &'a str,
    enums: Value,
    scene: &'a SceneInfo,
    collections: Raw,
    view_layers: Raw,
    objects: Raw,
    armatures: Raw,
    meshes: Raw,
    shape_keys: Raw,
    curves: Raw,
    cameras: Raw,
    lights: Raw,
    worlds: Raw,
    materials: Raw,
    actions: Vec<Action>,
    anim: Vec<AnimData>,
    fcurves: Raw,
    arrays: Value,
    image_files: &'a Map<String, Value>,
    material_ids: &'a Map<String, Value>,
    node_groups: &'a [String],
    images: &'a [String],
}
type Raw = Box<serde_json::value::RawValue>;

/// Records as JSON, made on every core.
fn list<S: Serialize, T: Borrow<S> + Sync>(v: &[T]) -> Result<Raw> {
    let run = v.len().div_ceil(rayon::current_num_threads() * 4).max(1);
    let parts: Vec<Vec<u8>> = v.par_chunks(run).map(|c| {
        let mut out = Vec::new();
        for x in c {
            out.push(b',');
            serde_json::to_writer(&mut out, x.borrow())?;
        }
        Ok(out)
    }).collect::<Result<_>>()?;
    let mut s = Vec::with_capacity(parts.iter().map(Vec::len).sum::<usize>() + 2);
    s.push(b'[');
    parts.iter().enumerate().for_each(|(i, p)| s.extend_from_slice(if i == 0 { &p[1..] } else { p }));
    s.push(b']');
    Ok(serde_json::value::RawValue::from_string(String::from_utf8(s)?)?)
}

/// An F-curve as the file has it, its keys at their place there.
#[derive(Serialize)]
struct CurveOut<'a> {
    array_index: i32,
    auto_smoothing: &'a str,
    data_path: &'a str,
    discrete: Option<bool>,
    ext: Option<usize>,
    extrapolation: &'a str,
    group: Option<&'a str>,
    integer: Option<bool>,
    keys: [usize; 2],
    modifiers: &'a [mkr_rig::scene::FModifier],
    mute: bool,
    sampled: bool,
}

fn write_all(path: &Path, parts: impl Iterator<Item = impl AsRef<[u8]>>) -> Result<()> {
    let f = std::fs::File::create(path).with_context(|| format!("{}", path.display()))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
    for p in parts {
        w.write_all(p.as_ref())?;
    }
    w.flush()?;
    Ok(())
}

impl Scene {
    /// Opens a scene file (a folder).
    pub fn read(dir: impl AsRef<Path>) -> Result<Scene> {
        let mut sc = Scene::from_doc(Doc::read(&dir)?);
        sc.read_handover(dir.as_ref())?;
        Ok(sc)
    }

    /// Writes the scene as it stands (on `frame` when given: a frame change) into the folder `dir`: the scene file, and
    /// beside it the meshes and materials the stages made (`handover/`).
    pub fn save(&mut self, dir: impl AsRef<Path>, frame: Option<i32>) -> Result<()> {
        self.save_on(dir.as_ref(), frame, None)
    }

    /// [`Scene::save`] of a scene read from a file and changed in a few places: what the file has of its keys is taken from
    /// there.
    pub fn amend(&mut self, dir: impl AsRef<Path>, frame: Option<i32>) -> Result<()> {
        let base = self.doc.dir.clone();
        self.save_on(dir.as_ref(), frame, Some(&base))
    }

    fn save_on(&mut self, dir: &Path, frame: Option<i32>, base: Option<&Path>) -> Result<()> {
        if let Some(f) = frame {
            self.goto(f)?;
        }
        self.pin();
        self.pay_all();
        self.pay_boxes()?;
        self.save_locals()?;
        self.save_variables();
        self.save_angles();
        self.mirror_all();
        if let Some(e) = self.stand.failed.first()
            && self.stand.failed.iter().any(|e| !e.starts_with("the bound box") && !e.starts_with("the evaluated mesh"))
        {
            bail!("save: {e}");
        }
        self.write(dir, base)
    }

    /// The bags' copies of every record a frame change wrote.
    pub(crate) fn mirror_all(&mut self) {
        for i in 0..self.doc.objects.len() {
            // A record a version shares is copied only when its bag is behind.
            let mut o = Object::clone(&self.doc.objects[i]);
            crate::scene::mirror(&mut o);
            if o != *self.doc.objects[i] {
                self.doc.objects[i] = Arc::new(o);
            }
        }
    }

    fn write(&self, dir: &Path, base: Option<&Path>) -> Result<()> {
        let d = &self.doc;
        std::fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
        let (here, there) = (std::fs::canonicalize(dir)?, std::fs::canonicalize(&d.dir).ok());
        ensure!(there != Some(here), "{}: the folder the scene was read from: write elsewhere", dir.display());
        // The curves in use, in the dump's order: actions', strips' own, drivers'.
        let mut order: Vec<usize> = Vec::with_capacity(d.fcurves.len());
        let mut at: HashMap<usize, usize> = HashMap::with_capacity(d.fcurves.len());
        let mut add = |c: usize| {
            at.entry(c).or_insert_with(|| {
                order.push(c);
                order.len() - 1
            });
        };
        d.actions.iter().flat_map(|a| &a.fcurves).for_each(|&c| add(c));
        for a in &d.anim {
            a.nla_tracks.iter().for_each(|t| each_strip(&t.strips, &mut |s| s.fcurves.iter().for_each(|&c| add(c))));
            a.drivers.iter().for_each(|x| add(x.fcurve));
        }
        let actions = d.actions.iter().map(|a| {
            let mut a = Action::clone(a);
            if !a.use_frame_range && a.fcurves.iter().any(|&c| d.fcurves[c].own.is_some()) {
                a.frame_range = key_range(d, &a.fcurves);
            }
            a.fcurves.iter_mut().for_each(|c| *c = at[c]);
            a
        }).collect();
        let anim = d.anim.iter().map(|a| {
            let mut a = AnimData::clone(a);
            for t in &mut a.nla_tracks {
                each_strip_mut(&mut t.strips, &mut |s: &mut NlaStrip| s.fcurves.iter_mut().for_each(|c| *c = at[c]));
            }
            a.drivers.iter_mut().for_each(|x| x.fcurve = at[&x.fcurve]);
            a
        }).collect();
        let base = base.and_then(|b| Some((b, Places::amended(d, &order)?)));
        let (base, places) = base.map_or_else(|| (None, Places::whole(d, &order)), |(b, p)| (Some(b), p));
        let [n, m] = places.len;
        let curves: Vec<CurveOut> = order.iter().enumerate().map(|(i, &c)| {
            let f: &FCurve = &d.fcurves[c];
            let k = d.curve_keys(f);
            // Flags `keyframe_insert` set show only where a segment of the curve does.
            let hidden = self.stand.true_flags.contains(&(c as u32)) && f.own.as_ref().is_some_and(|k| !shows_flags(k));
            CurveOut {
                array_index: f.array_index,
                auto_smoothing: &f.auto_smoothing,
                data_path: &f.data_path,
                discrete: f.discrete.filter(|_| !hidden),
                ext: k.ext.as_ref().map(|_| places.ext[i]),
                extrapolation: &f.extrapolation,
                group: f.group.as_deref(),
                integer: f.integer.filter(|_| !hidden),
                keys: [places.keys[i], k.len()],
                modifiers: &f.modifiers,
                mute: f.mute,
                sampled: f.sampled,
            }
        }).collect();
        let array = |name: &str, bytes: fn(mkr_rig::scene::CurveKeys<'_>) -> &[u8], one: usize, handles: bool| -> Result<()> {
            let (to, at) = (dir.join(name), if handles { &places.ext } else { &places.keys });
            match (base, &places.fresh) {
                (Some(b), Some(fresh)) => patched(&b.join(name), &to, fresh.iter().map(|&i| (at[i] * one, bytes(d.keys(order[i]))))),
                _ => write_all(&to, order.iter().map(|&c| bytes(d.keys(c)))),
            }
        };
        let spec = |file: &str, dtype: &str, shape: Value| json!({"file": file, "dtype": dtype, "shape": shape});
        let doc = || -> Result<Vec<u8>> {
            let out = Out {
                format: mkr_rig::scene::FORMAT,
                blender: &d.blender,
                file: &d.file,
                enums: json!({
                    "interpolation": {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2, "BACK": 3, "BOUNCE": 4, "CIRC": 5, "CUBIC": 6,
                        "ELASTIC": 7, "EXPO": 8, "QUAD": 9, "QUART": 10, "QUINT": 11, "SINE": 12},
                    "easing": {"AUTO": 0, "EASE_IN": 1, "EASE_OUT": 2, "EASE_IN_OUT": 3},
                    "handle_type": {"FREE": 0, "AUTO": 1, "VECTOR": 2, "ALIGNED": 3, "AUTO_CLAMPED": 4},
                }),
                scene: &d.scene,
                collections: list::<Collection, _>(&d.collections)?,
                view_layers: list::<ViewLayer, _>(&d.view_layers)?,
                objects: list::<Object, _>(&d.objects)?,
                armatures: list::<Armature, _>(&d.armatures)?,
                meshes: list::<Mesh, _>(&d.meshes)?,
                shape_keys: list::<ShapeKeys, _>(&d.shape_keys)?,
                curves: list::<CurveData, _>(&d.curves)?,
                cameras: list::<Camera, _>(&d.cameras)?,
                lights: list::<Light, _>(&d.lights)?,
                worlds: list::<World, _>(&d.worlds)?,
                materials: list::<Material, _>(&d.materials)?,
                actions,
                anim,
                fcurves: list::<CurveOut, _>(&curves)?,
                arrays: json!({
                    "key_frame": spec("key_frame.f32", "float32", json!([n])),
                    "key_value": spec("key_value.f32", "float32", json!([n])),
                    "key_interp": spec("key_interp.u8", "uint8", json!([n])),
                    "key_ext_f32": spec("key_ext.f32", "float32", json!([m, 7])),
                    "key_ext_u8": spec("key_ext.u8", "uint8", json!([m, 3])),
                }),
                image_files: &d.image_files,
                material_ids: &d.material_ids,
                node_groups: &d.node_groups,
                images: &d.images,
            };
            Ok(serde_json::to_vec(&out)?)
        };
        let mut done: [Result<()>; 6] = std::array::from_fn(|_| Ok(()));
        let [a, b, c, e, g, h] = &mut done;
        rayon::scope(|s| {
            s.spawn(|_| *a = array("key_frame.f32", |k| bytemuck::cast_slice(k.frame), 4, false));
            s.spawn(|_| *b = array("key_value.f32", |k| bytemuck::cast_slice(k.value), 4, false));
            s.spawn(|_| *c = array("key_interp.u8", |k| k.interp, 1, false));
            s.spawn(|_| *e = array("key_ext.f32", |k| k.ext.map_or(&[][..], |x| bytemuck::cast_slice(x.f32)), 28, true));
            s.spawn(|_| *g = array("key_ext.u8", |k| k.ext.map_or(&[][..], |x| x.u8.as_flattened()), 3, true));
            s.spawn(|_| *h = self.write_handover(dir));
        });
        let text = doc()?;
        std::fs::write(dir.join("scene.json"), text)?;
        done.into_iter().collect()
    }
}
