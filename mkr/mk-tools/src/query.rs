//! `mk q`: any question about a built scene, over frames (docs/design.md: Expressions).

use anyhow::{Result, anyhow};
use mk_base::project::parse_frames;
use mk_base::pyjson::Repr;
use mk_ctx::colliders::{find_armature, is_model};
use mk_ctx::keys::shape_keys;
use mk_ctx::rig::{BoneMap, model_meshes, pmx_name};
use mk_scene::{Action, Collection, Generic, Scene};
use serde_json::{Map, Value, json};

use crate::checks::scene::{open, scene_for};
use crate::checks::scene_word;
use crate::checks::space::{Space, json as as_json};
use crate::common::{OrUsage, ProjectArg, emit, usage};

const HELP: &str = "\
Evaluate a Python expression in a scene on frames and print the values (vectors print as lists). The same
expression language is used by check arguments (`a`, `b`, `points`), mk look --target and the `anchor` / `center` of
transitions and inserts.

The scene: the given scene file (`build/<name>.scene/`), else the project's last build. What the expression names is read
once for all the frames.

Names available in EXPR:
  bone(NAME[, armature])  world-space view of a posed bone: .head .tail .center .dir .length .matrix .quat .local_quat
                          NAME is a Blender name, a semantic name (head, wrist.R, index2.L) or a PMX name (右手首)
  obj(NAME)               world-space view of an object: .loc .matrix .quat .euler .dims .bbox .visible
  morph(NAME[, armature]) shape-key value on the model's meshes
  cam()                   the active camera (an obj view); screen(point[, camera]) -> (x, y, depth): x, y in 0..1 of the
                          frame from its bottom left, depth in metres in front of the camera
  dist(a, b), angle(a, b) helpers (metres; degrees)
  arm(NAME), scene, bpy, np, math, Vector, fps, frame0     (scene and bpy: their stored data, by Blender's names)
  frame, t                the frame being evaluated and its clip seconds (t is None without a project)

Examples:
  mk q build/film.scene 'bone(\"head\").head' --frames 181:280
  mk q 'dist(bone(\"index_tip.R\").head, obj(\"Pen\").loc)' --frames all --summary
  mk q build/film.scene --list bones
";

/// evaluate an expression over frames
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// an optional scene file (default: the project's last build) and one quoted expression
    #[arg(value_name = "[SCENE] EXPR")]
    pub args: Vec<String>,
    /// frame spec: 181:280, 181:280:5, 100,140,200, t=1.5:3.0 (clip seconds), all (default: the project's frame0; without
    /// a project the scene's first frame)
    #[arg(long)]
    pub frames: Option<String>,
    /// list names instead: armatures bones semantic morphs cameras markers collections actions objects materials
    #[arg(long, value_name = "KIND")]
    pub list: Option<String>,
    /// which armature `bone()` uses when the scene has several
    #[arg(long)]
    pub armature: Option<String>,
    /// print min/max/mean instead of every value
    #[arg(long)]
    pub summary: bool,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// The names of a kind of thing in the scene.
fn listed(sc: &mut Scene, kind: &str, armature: &str) -> Result<Value> {
    Ok(match kind {
        "armatures" => {
            let all = sc.scene_objects().into_iter().filter(|&a| sc[a].kind == "ARMATURE");
            Value::Array(all.map(|a| {
                json!({"name": sc[a].name, "root": sc[a].parent, "bones": sc[a].pose.as_ref().map_or(0, |p| p.bones.len()), "mmd": is_model(sc, a)})
            }).collect())
        }
        "bones" => {
            let arm = find_armature(sc, armature)?;
            let map = BoneMap::read(sc, arm);
            let rest = &sc[sc.armature_of(arm)?].bones;
            let pose = sc[arm].pose.as_ref().map_or(&[][..], |p| &p.bones);
            Value::Array(pose.iter().map(|b| {
                let semantic = map.iter().filter(|m| m.1 == b.name).last().map(|m| m.0);
                let parent = rest.iter().find(|r| r.name == b.name).and_then(|r| r.parent.as_deref());
                json!({"name": b.name, "jp": pmx_name(b), "semantic": semantic, "parent": parent})
            }).collect())
        }
        "semantic" => {
            let arm = find_armature(sc, armature)?;
            Value::Object(BoneMap::read(sc, arm).iter().map(|(s, b)| (s.to_owned(), json!(b))).collect())
        }
        "morphs" => {
            let arm = find_armature(sc, armature)?;
            let meshes = model_meshes(sc, arm);
            let keys = |o| shape_keys(sc, o).map_or(vec![], |k| sc[k].blocks.iter().skip(1).map(|b| json!({"mesh": sc[o].name, "name": b.name})).collect());
            Value::Array(meshes.into_iter().flat_map(keys).collect())
        }
        "cameras" => {
            let mut out = Vec::new();
            for o in sc.scene_objects() {
                if let Some(mk_scene::Data::Camera(c)) = sc.data(o) {
                    let at = sc.world(o)?.translation().to_f64();
                    out.push(json!({"name": sc[o].name, "lens": sc[c].f64("lens")?, "loc": at}));
                }
            }
            Value::Array(out)
        }
        "markers" => {
            let mut all: Vec<_> = sc.info().markers.iter().collect();
            all.sort_by_key(|m| m.frame);
            Value::Array(all.into_iter().map(|m| json!({"name": m.name, "frame": m.frame, "camera": m.camera})).collect())
        }
        "collections" => {
            let mut all: Vec<(&str, usize)> = sc.ids::<Collection>().into_iter().map(|c| (sc[c].name.as_str(), sc[c].objects.len())).collect();
            all.sort_unstable();
            Value::Array(all.into_iter().map(|(n, k)| json!({"name": n, "objects": k})).collect())
        }
        "actions" => {
            Value::Array(sc.ids::<Action>().into_iter().map(|a| json!({"name": sc[a].name, "fcurves": sc[a].fcurves.len(), "range": sc.action_range(a)})).collect())
        }
        "objects" => {
            let mut out = Vec::new();
            for o in sc.scene_objects() {
                let ob = sc.object(o);
                out.push(json!({"name": ob.name, "type": ob.kind, "parent": ob.parent, "hide_render": ob.hide_render}));
            }
            Value::Array(out)
        }
        "materials" => {
            // `match`: the name a [vector] materials rule matches.
            let mut users: Vec<(&str, Vec<&str>)> = Vec::new();
            for o in sc.scene_objects() {
                for m in sc[o].material_slots.iter().filter_map(|s| s.material.as_deref()) {
                    let i = users.iter().position(|u| u.0 == m).unwrap_or_else(|| {
                        users.push((m, vec![]));
                        users.len() - 1
                    });
                    if !users[i].1.contains(&sc[o].name.as_str()) {
                        users[i].1.push(&sc[o].name);
                    }
                }
            }
            Value::Array(users.into_iter().map(|(n, obs)| json!({"name": n, "match": rule_name(n), "objects": obs})).collect())
        }
        _ => return Err(usage(format_args!(
            "unknown kind {}: armatures bones semantic morphs cameras markers collections actions objects materials", kind.repr()
        ))),
    })
}

/// The name a `[vector] materials` rule matches: a material's without the number a second one of the name got.
fn rule_name(name: &str) -> &str {
    match name.rsplit_once('.') {
        Some((base, n)) if n.len() == 3 && n.bytes().all(|b| b.is_ascii_digit()) => base,
        _ => name,
    }
}

/// The least, greatest and mean of numbers; of points each axis's range and their lengths'.
fn summary(values: &[Value]) -> Value {
    let range = |v: &mut dyn Iterator<Item = f64>| v.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x), b.max(x)));
    let nums: Vec<f64> = values.iter().filter_map(Value::as_f64).collect();
    if nums.len() == values.len() && !nums.is_empty() {
        let (lo, hi) = range(&mut nums.iter().copied());
        return json!({"min": lo, "max": hi, "mean": nums.iter().sum::<f64>() / nums.len() as f64, "n": nums.len()});
    }
    let points: Option<Vec<Vec<f64>>> = values.iter().map(|v| v.as_array().filter(|a| !a.is_empty())?.iter().map(Value::as_f64).collect()).collect();
    match points {
        Some(p) if !p.is_empty() && p.iter().all(|v| v.len() == p[0].len()) => {
            let axis: Vec<(f64, f64)> = (0..p[0].len()).map(|i| range(&mut p.iter().map(|v| v[i]))).collect();
            let (lo, hi) = range(&mut p.iter().map(|v| v.iter().map(|c| c * c).sum::<f64>().sqrt()));
            json!({"axis_min": axis.iter().map(|a| a.0).collect::<Vec<_>>(), "axis_max": axis.iter().map(|a| a.1).collect::<Vec<_>>(),
                   "length_min": lo, "length_max": hi, "n": p.len()})
        }
        _ => json!({"n": values.len(), "note": "values are not all numbers or vectors"}),
    }
}

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.find()?;
    let mut pos = args.args.clone();
    let named = scene_word(&mut pos);
    let path = scene_for(named.as_deref(), proj.as_ref()).or_usage()?.ok_or_else(|| {
        usage("no scene: pass a scene file, or run inside a project whose mk.toml sets [project] blend")
    })?;
    if let Some(kind) = &args.list {
        let items = listed(&mut open(&path)?, kind, args.armature.as_deref().unwrap_or(""))?;
        return emit(&json!({"scene": path, "kind": kind, "items": items}));
    }
    let [expr] = &pos[..] else { return Err(usage("pass exactly one EXPR (quote it)")) };
    let mut sc = open(&path)?;
    let frames = match (&args.frames, &proj) {
        (Some(s), p) => parse_frames(s, p.as_ref()).or_usage()?,
        (None, Some(p)) => vec![p.frame0 as f64],
        (None, None) => vec![sc.frame_start() as f64],
    };
    if frames.is_empty() {
        return Err(anyhow!("no frames"));
    }
    let values: Vec<Value> =
        Space::new(&mut sc, &frames, args.armature.as_deref(), proj.as_ref())?.values(&mut sc, expr)?.iter().map(as_json).collect();
    let shown = |f: f64| if f.fract() == 0.0 { json!(f as i64) } else { json!(f) };
    let mut out = Map::from_iter([("scene".to_owned(), json!(path)), ("expr".to_owned(), json!(expr))]);
    if args.summary {
        out.insert("summary".into(), summary(&values));
        out.insert("frames".into(), json!([shown(frames[0]), shown(frames[frames.len() - 1]), frames.len()]));
    } else {
        out.insert("frames".into(), Value::Array(frames.iter().map(|&f| shown(f)).collect()));
        out.insert("values".into(), Value::Array(values));
    }
    emit(&out)
}
