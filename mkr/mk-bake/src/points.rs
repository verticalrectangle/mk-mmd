//! The points of the scene the cut's effects are drawn at.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};
use glam::DMat4;
use mk_base::expr::{Args, Expr, Func, Object as Thing, PyError, Scope, Value as Said};
use mk_base::xf::{Matrix4, Vector3};
use mk_film::cut::{CutPlan, Item};
use mkr_rig::bakerows::{find_bone, reads_point};
use mkr_rig::eval::Evaluator;
use mkr_rig::frame::Frame;
use mkr_rig::scene::{Object, Scene as Doc};
use rayon::prelude::*;
use serde_json::{Map, Value, json};

/// `lit.points` without its rows' places: per point its expression and the runs `[k0, k1, shot]` of the bake's frames it is
/// read on.
pub fn points(cut: &CutPlan, frame0: i64, frames: usize) -> Result<Map<String, Value>> {
    // key -> its expression, and per frame the shot (the last layer of a frame says which)
    let mut of: BTreeMap<&str, (&str, BTreeMap<usize, &str>)> = BTreeMap::new();
    let layers = if cut.has_effects() { cut.demands(None)? } else { Default::default() };
    for f in layers.frames() {
        let Some(k) = usize::try_from(f - frame0).ok().filter(|&k| k < frames) else { continue };
        for item in layers.of(f) {
            if let Item::Point { key, expr, shot } = item {
                of.entry(key).or_insert_with(|| (expr, BTreeMap::new())).1.insert(k, shot);
            }
        }
    }
    Ok(of.into_iter().map(|(key, (expr, shots))| {
        let mut runs: Vec<(usize, usize, &str)> = Vec::new();
        for (k, shot) in shots {
            match runs.last_mut() {
                Some(r) if r.1 == k && r.2 == shot => r.1 = k + 1,
                _ => runs.push((k, k + 1, shot)),
            }
        }
        (key.to_owned(), json!({"expr": expr, "offset": 0, "frames": runs, "errors": []}))
    }).collect())
}

type Names = HashMap<String, HashMap<String, String>>;

/// What a point's expression may name on one frame.
struct At<'a> {
    doc: &'a Doc,
    ev: &'a Evaluator<'static>,
    index: &'a HashMap<&'a str, usize>,
    bones: &'a Names,
    frame: &'a Frame,
    /// The scene's and the clip's: the frame, the seconds.
    fps: f64,
    frame0: i64,
}

/// A thing of the scene where it is: what of it an expression reads, by name.
struct Placed {
    what: &'static str,
    parts: Vec<(&'static str, Said)>,
}

impl Thing for Placed {
    fn type_name(&self) -> &str {
        self.what
    }

    fn attr(&self, name: &str) -> Result<Option<Said>, PyError> {
        Ok(self.parts.iter().find(|p| p.0 == name).map(|p| p.1.clone()))
    }
}

impl At<'_> {
    fn placed(&self, name: &str, args: &Args) -> Result<Placed> {
        let first = args.text(0, "name", name)?.ok_or_else(|| anyhow!("{name}() takes a name"))?;
        if name == "obj" {
            let o = *self.index.get(first).ok_or_else(|| anyhow!("no object '{first}'"))?;
            let m = Matrix4::from(self.frame.matrix_world[o]);
            return Ok(Placed { what: "object", parts: vec![
                ("loc", m.translation().into()), ("matrix", m.into()), ("quat", m.to_quaternion().into()), ("name", first.into()),
            ] });
        }
        let arm = args.text(1, "armature", name)?.ok_or_else(|| anyhow!("bone('{first}') without its armature"))?;
        let (o, b) = find_bone(self.doc, self.index, self.bones, first, arm)?;
        let slot = self.ev.layout().armatures.iter().position(|&a| a == o).ok_or_else(|| anyhow!("'{arm}' has no pose"))?;
        let length = self.doc.armature(self.doc.objects[o].data.as_deref().unwrap_or(""))?.bones[b].length;
        let m: DMat4 = self.frame.matrix_world[o] * self.frame.bones[slot][b];
        let (head, tail) = (Vector3::from(m.w_axis.truncate()), Vector3::from(m.transform_point3(glam::DVec3::new(0.0, length, 0.0))));
        let m = Matrix4::from(m);
        Ok(Placed { what: "bone", parts: vec![
            ("head", head.into()), ("tail", tail.into()), ("center", Vector3::into((head + tail) / 2.0f32)), ("dir", (tail - head).normalized().into()),
            ("length", (tail - head).length().into()), ("matrix", m.into()), ("quat", m.to_quaternion().into()), ("name", first.into()),
        ] })
    }
}

impl Scope for At<'_> {
    fn get(&self, name: &str) -> Option<Said> {
        Some(match name {
            "bone" | "obj" => Said::Func(Func::Scoped(name.to_owned())),
            "frame" => self.frame.frame.into(),
            "t" => ((self.frame.frame - self.frame0 as f64) / self.fps).into(),
            "fps" => self.fps.into(),
            "frame0" => self.frame0.into(),
            _ => return None,
        })
    }

    fn call(&self, name: &str, args: &Args) -> Result<Said, PyError> {
        self.placed(name, args).map(Said::object).map_err(|e| PyError::new("KeyError", format!("{e:#}")))
    }
}

/// Where each point is whose expression the walk does not read itself, on every frame it is read on (`source`: the scene's
/// frame a row shows).
pub fn places(points: &Map<String, Value>, ev: &Evaluator<'static>, bones: &Names, n: usize, fps: f64, frame0: i64, source: impl Fn(usize) -> f64 + Sync) -> Result<HashMap<String, Arc<Vec<[f64; 3]>>>> {
    let doc = ev.scene();
    let index: HashMap<&str, usize> = doc.objects.iter().enumerate().map(|(i, o): (usize, &Arc<Object>)| (o.name.as_str(), i)).collect();
    let mut asked: Vec<(&String, Expr, Vec<usize>)> = Vec::new();
    for (key, p) in points {
        let text = p["expr"].as_str().unwrap_or("");
        if reads_point(text, doc, &index, bones) {
            continue;
        }
        let on = crate::read::list(&p["frames"]).iter()
            .flat_map(|r| r[0].as_u64().unwrap_or(0) as usize..r[1].as_u64().unwrap_or(0) as usize).collect();
        asked.push((key, Expr::parse(text, "a layer's point").with_context(|| format!("point '{key}': {text}"))?, on));
    }
    let mut of_frame: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, a) in asked.iter().enumerate() {
        a.2.iter().for_each(|&k| of_frame.entry(k).or_default().push(i));
    }
    let of_frame: Vec<_> = of_frame.into_iter().collect();
    let rows: Vec<Vec<(usize, usize, [f64; 3])>> = of_frame.par_iter().with_min_len(16).map_init(|| (ev.state(), ev.new_frame()), |(st, fr), (k, on)| {
        ev.eval_with(st, source(*k), fr)?;
        let at = At { doc, ev, index: &index, bones, frame: fr, fps, frame0 };
        on.iter().map(|&i| {
            let (key, e, _) = &asked[i];
            let what = || format!("point '{key}' on frame {}: {}", fr.frame, e.text());
            let v = e.eval(&at).with_context(what)?;
            let v: [f64; 3] = match &v {
                Said::Vector(v) => v.parts().iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
                Said::Tuple(l) | Said::List(l) => l.iter().map(|x| match x {
                    Said::Int(i) => Ok(*i as f64),
                    Said::Float(f) => Ok(*f),
                    x => bail!("{}: {x:?} is no number", what()),
                }).collect::<Result<_>>()?,
                v => bail!("{}: {v:?} is no point", what()),
            }.try_into().map_err(|_| anyhow!("{}: not three numbers", what()))?;
            Ok((i, *k, v))
        }).collect()
    }).collect::<Result<_>>()?;
    let mut out: Vec<Vec<[f64; 3]>> = asked.iter().map(|_| vec![[f64::NAN; 3]; n]).collect();
    for (i, k, v) in rows.into_iter().flatten() {
        out[i][k] = v;
    }
    Ok(asked.iter().zip(out).map(|(a, r)| (a.0.clone(), Arc::new(r))).collect())
}
