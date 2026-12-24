//! The shot cameras as the shots stage left them: whether a later stage changed one decides if it can be made again on the
//! built scene (`recamera.py`). Which other things of the scene read a camera is the driver's question, not this module's.

use crate::ctx::Ctx;
use anyhow::Result;
use mk_scene::{Data, Object, ObjectId, Props, Scene, Val};
use serde::Deserialize;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

const CAMERA_PATHS: [&str; 13] = [
    "lens", "sensor_width", "sensor_height", "sensor_fit", "clip_end", "shift_x", "shift_y", "type", "ortho_scale", "dof",
    "panorama_type", "fisheye_fov", "fisheye_lens",
];

/// The scene's shot table, `[{name, from, to, cameras: {aspect: camera}}]`.
pub fn shot_table(sc: &Scene) -> Vec<Value> {
    match sc.info().custom.0.get("mk_shots") {
        Some(Val::Str(s)) => serde_json::from_str(s).unwrap_or_default(),
        _ => Vec::new(),
    }
}

/// The cameras of the shot table that are in the scene, by name. The looks are read past: they are megabytes.
pub fn cameras(sc: &Scene) -> Vec<(String, ObjectId)> {
    #[derive(Deserialize)]
    struct Shot<'a> {
        #[serde(borrow, default)]
        cameras: BTreeMap<Cow<'a, str>, Cow<'a, str>>,
    }
    let table = sc.info().custom.0.get("mk_shots").and_then(Val::as_str).unwrap_or("[]");
    let shots: Vec<Shot> = serde_json::from_str(table).unwrap_or_default();
    let names: BTreeSet<String> = shots.into_iter().flat_map(|s| s.cameras.into_values().map(Cow::into_owned)).collect();
    names.into_iter().filter_map(|n| sc.find::<Object>(&n).map(|id| (n, id))).collect()
}

struct Digest(blake3::Hasher);

impl Digest {
    fn text(&mut self, s: &str) {
        self.0.update(&(s.len() as u64).to_le_bytes());
        self.0.update(s.as_bytes());
    }

    fn numbers(&mut self, v: &[f64]) {
        self.0.update(&(v.len() as u64).to_le_bytes());
        self.0.update(bytemuck::cast_slice(v));
    }
}

/// A hash of a camera: its keys (all but the clip stage's `clip_start`), what is not keyed of its settings, its parent,
/// constraints, modifiers and drivers.
pub fn state(sc: &mut Scene, cam: ObjectId) -> String {
    let mut h = Digest(blake3::Hasher::new());
    let data = sc.data(cam);
    let mut keyed = BTreeSet::new();
    for owner in std::iter::once(Data::Object(cam)).chain(data) {
        let on_object = matches!(owner, Data::Object(_));
        h.text(if on_object { "object" } else { "data" });
        if let Some(a) = sc.action_of(owner) {
            for i in sc[a].fcurves.clone() {
                let c = sc.curve_id(i);
                let (path, index, line) = (sc[c].data_path.clone(), sc[c].array_index, sc[c].extrapolation.clone());
                if path == "clip_start" {
                    continue;
                }
                let mute = sc[c].mute;
                h.text(&format!("{path}[{index}] {line} {mute}"));
                let k = sc.curve_keys(c);
                h.numbers(&k.frame);
                h.numbers(&k.value);
                h.0.update(&k.interp);
                keyed.insert((on_object, path));
            }
        }
        for c in sc.anim(owner).map_or(&[][..], |a| &a.drivers).iter().map(|d| sc.curve_id(d.fcurve)) {
            h.text(&format!("driver {}", sc[c].data_path));
        }
    }
    let free = |on_object: bool, path: &str| !keyed.contains(&(on_object, path.to_owned()));
    let o = sc.object(cam);
    for (path, v) in [
        ("location", &o.location[..]),
        ("rotation_quaternion", &o.rotation_quaternion),
        ("rotation_euler", &o.rotation_euler),
        ("scale", &o.scale),
        ("hide_render", &[f64::from(u8::from(o.hide_render))]),
        ("hide_viewport", &[f64::from(u8::from(o.hide_viewport))]),
    ] {
        if free(true, path) {
            h.text(path);
            h.numbers(v);
        }
    }
    h.text(&o.rotation_mode);
    h.text(&format!("{:?} {}", o.parent, o.parent_type));
    for kind in o.constraints.iter().map(|c| &c.kind).chain(o.modifiers.iter().map(|m| &m.kind)) {
        h.text(kind);
    }
    if let Some(Data::Camera(c)) = data {
        let c = &sc[c];
        h.text(&c.name);
        let settings: &Props = &c.props;
        for path in CAMERA_PATHS.into_iter().filter(|p| free(false, p)) {
            // a setting inside one that has several (the depth of field) counts unless itself is keyed
            match settings.0.get(path) {
                Some(Val::Map(inner)) => {
                    for (k, v) in inner.iter().filter(|(k, _)| free(false, &format!("{path}.{}", k.as_str()))) {
                        h.text(&format!("{path}.{}={v:?}", k.as_str()));
                    }
                }
                v => h.text(&format!("{path}={v:?}")),
            }
        }
    }
    h.0.finalize().to_hex()[..32].to_owned()
}

/// After the shots stage: the cameras as it left them, into `ctx.camera_states`.
pub fn watch(ctx: &mut Ctx) -> Result<()> {
    ctx.camera_states = cameras(&ctx.sc).into_iter().map(|(name, id)| (name, state(&mut ctx.sc, id))).collect();
    Ok(())
}

/// On the finished scene: the cameras a stage after shots changed.
pub fn touched(ctx: &mut Ctx) -> Vec<String> {
    let now = cameras(&ctx.sc);
    now.into_iter().filter(|(name, id)| ctx.camera_states.get(name) != Some(&state(&mut ctx.sc, *id))).map(|c| c.0).collect()
}
