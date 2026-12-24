//! What a project asks of its cuts and effects: every wrong ask refused in the words that say what to change, every
//! right one taken with the defaults its kind has. The asks are `data/asked.jsonl.gz`, one a line.

#[path = "../../mk-base/tests/asks/mod.rs"]
mod asks;

use asks::hold;
use mk_base::palette::{self, Palette};
use mk_base::project::Project;
use mk_film::cut::{CutPlan, Insert, Motion, Shape, Transition, look, medium, rings, spans};
use mk_film::render::Keep;
use mk_film::fx;
use serde_json::{Value, json};

const ASKED: &[u8] = include_bytes!("data/asked.jsonl.gz");

fn colours(v: &Value) -> Palette {
    let slots = v.as_object().unwrap().iter().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?)));
    palette::get(palette::DEFAULT, slots).unwrap()
}

fn tables(v: &Value) -> toml::Table {
    toml::Table::try_from(v).unwrap()
}

/// The stretches of frames with one same thing on them: `[first, last, what]`.
fn runs(frames: std::ops::Range<i64>, on: impl Fn(i64) -> Option<Value>) -> Vec<Value> {
    let mut out: Vec<(i64, i64, Value)> = Vec::new();
    for (f, v) in frames.filter_map(|f| Some((f, on(f)?))) {
        match out.last_mut() {
            Some((_, last, w)) if *last == f - 1 && *w == v => *last = f,
            _ => out.push((f, f, v)),
        }
    }
    out.into_iter().map(|r| json!(r)).collect()
}

/// How far a transition is on each of its frames: the scale and turn of its figure, or the share of its way.
fn far(t: &Transition) -> Vec<Value> {
    (0..t.n)
        .filter_map(|k| match t.motion {
            Motion::Expand(_) | Motion::Collapse(_) => Some(json!(t.pose(k, Some(20.0)).unwrap())),
            Motion::Slash(_) | Motion::Whip(_) | Motion::Slice(_) | Motion::Page(_) => Some(json!(t.progress(k as f64))),
            _ => None,
        })
        .collect()
}

/// What an insert shows on its frames, the one before and the one after: a split's panels over 1000 px, how open an iris is.
fn within(i: &Insert) -> Vec<Value> {
    (i.f0 - 1..=i.f1)
        .filter_map(|f| match i.shape {
            Shape::Split(_) => {
                let panels = i.halves(f)?.panels(0.4, 1000.0, "right");
                Some(panels.iter().map(|p| json!([p.host, p.start, p.size])).collect())
            }
            Shape::Iris(_) => i.opening(f as f64).map(|o| json!([o.open, o.p])),
            _ => None,
        })
        .collect()
}

/// A layer without its folder's name, which each program makes in its own way.
fn keyless(mut layer: Value) -> Value {
    layer.as_object_mut().unwrap().remove("key");
    layer
}

/// The shots an insert names, each once.
fn shots_of<'a>(v: &'a Value, names: &mut Vec<&'a str>) {
    match v {
        Value::Object(o) => o.iter().for_each(|(k, v)| match (k.as_str(), v) {
            ("shot", Value::String(n)) if !names.contains(&n.as_str()) => names.push(n),
            ("shots", Value::Array(all)) => all.iter().filter_map(Value::as_str).for_each(|n| {
                if !names.contains(&n) {
                    names.push(n);
                }
            }),
            _ => shots_of(v, names),
        }),
        Value::Array(a) => a.iter().for_each(|v| shots_of(v, names)),
        _ => {}
    }
}

#[test]
fn an_effect_is_taken_with_its_defaults_or_refused_with_the_reason() {
    hold(ASKED, "framefx.normalize", 250, |a| {
        let what = a.at(2).as_str().unwrap_or("fx");
        fx::normalize(a.at(0), &colours(a.at(1)), what).map(Value::Object)
    });
}

#[test]
fn a_cut_shows_each_shot_layer_and_effect_on_its_frames_or_is_refused_with_the_reason() {
    hold(ASKED, "transition.plan", 350, |a| {
        let plan = CutPlan::of(&tables(a.at(0)), a.at(1).as_f64().unwrap(), a.at(2).as_i64().unwrap(), &colours(a.at(3)))?;
        let layers = plan.demands(None)?;
        let asked = |f: i64| {
            let of: Vec<Value> = layers.of(f).map(|i| keyless(json!(i))).collect();
            (!of.is_empty()).then(|| of.into())
        };
        let shots = runs(-3..400, |f| plan.cut_shot(f).map(Value::from));
        let turned = plan.transitions.iter().filter(|t| t.still().is_none());
        let transitions: Vec<Value> = turned.map(|t| json!([t.first, t.last, far(t)])).collect();
        let inserts: Vec<Value> = plan.inserts.iter().map(|i| json!([i.f0, i.f1, within(i)])).collect();
        Ok(json!({"shots": shots, "layers": runs(-400..4000, asked), "transitions": transitions, "inserts": inserts}))
    });
}

#[test]
fn an_insert_is_taken_or_refused_with_the_reason() {
    hold(ASKED, "transition.normalize_insert", 60, |a| {
        let mut names = vec!["cut"];
        shots_of(a.at(0), &mut names);
        let shot = |(i, n): (usize, &&str)| json!({"name": n, "from": 1000 * i, "to": 1000 * (i + 1)});
        let shots: Vec<Value> = names.iter().enumerate().map(shot).collect();
        let data = tables(&json!({"output": [{"name": "o"}], "shot": shots, "insert": [a.at(0)]}));
        CutPlan::of(&data, 30.0, 1, &colours(a.at(1))).map(|_| Value::Null)
    });
}

#[test]
fn a_medium_window_is_refused_with_the_reason() {
    hold(ASKED, "medium.normalize", 9, |a| {
        let mut data = tables(&json!({"medium": a.at(0)}));
        if !a.at(3).is_null() {
            data.insert("vector".into(), toml::Value::Table(tables(a.at(3))));
        }
        let outputs: Vec<String> = serde_json::from_value(a.at(1).clone())?;
        let (fps, frame0) = (a.at(4).as_f64().unwrap(), a.at(5).as_i64().unwrap());
        medium::normalize(&data, &outputs, &colours(a.at(2)), fps, frame0, a.at(6).as_i64()).map(|_| Value::Null)
    });
}

#[test]
fn a_transition_is_refused_with_the_reason() {
    hold(ASKED, "transition.normalize_transition", 35, |a| {
        let shots = json!([{"name": "a", "from": 0.0, "to": 2.0}, {"name": "b", "from": 2.0, "to": 4.0}]);
        let data = tables(&json!({"output": [{"name": "o"}], "shot": shots, "transition": [a.at(0)]}));
        CutPlan::of(&data, 30.0, 1, &colours(a.at(1))).map(|_| Value::Null)
    });
}

#[test]
fn a_shot_s_look_is_taken_or_refused_with_the_reason() {
    hold(ASKED, "shotstyle.normalize", 89, |a| {
        let film = (!a.at(2).is_null()).then(|| toml::Value::Table(tables(a.at(2))));
        look::normalize(&tables(a.at(0)), &colours(a.at(1)), film.as_ref()).map(|_| Value::Null)
    });
}

#[test]
fn a_ring_and_a_span_of_the_grade_are_taken_or_refused_with_the_reason() {
    hold(ASKED, "rings.normalize", 9, |a| {
        rings::normalize(&tables(&json!({"ring": a.at(0)})), &colours(a.at(1))).map(|_| Value::Null)
    });
    hold(ASKED, "spans", 15, |a| {
        let n = |i: usize| a.at(i).as_i64().unwrap();
        spans::post_spans(&tables(a.at(0)), a.at(1).as_f64().unwrap(), n(2), n(3)).map(|_| Value::Null)
    });
}

#[test]
fn a_part_of_the_film_holds_its_frames_or_is_refused_with_the_reason() {
    hold(ASKED, "excerpts", 8, |a| {
        let outputs: Vec<String> = serde_json::from_value(a.at(3).clone())?;
        let data = tables(&json!({"excerpt": a.at(0)}));
        Ok(json!(spans::excerpts(&data, a.at(1).as_f64().unwrap(), a.at(2).as_f64().unwrap(), &outputs)?))
    });
}

#[test]
fn a_window_names_the_shots_whose_look_it_hides() {
    hold(ASKED, "medium.replaced", 2, |a| {
        Ok(json!(medium::replaced(&tables(a.at(0)), a.at(1).as_f64().unwrap(), a.at(2).as_i64().unwrap())))
    });
}

#[test]
fn materials_kept_in_colour_are_someone_s_or_refused_with_the_reason() {
    let folder = std::env::temp_dir().join(format!("mk_film_asked_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("mk.toml");
    hold(ASKED, "keep.spec", 6, |a| {
        let project = json!({"name": "a", "fps": 30, "frame0": 1, "duration": 1.0});
        let data = tables(&json!({"project": project, "post": a.at(0), "cast": a.at(1)}));
        std::fs::write(&file, data.to_string())?;
        let keep = Keep::of(&Project::load(&file)?)?;
        let who = |k: &Keep| k.armature.trim_end_matches("_arm").to_lowercase();
        Ok(keep.map_or(Value::Null, |k| json!({"cast": who(&k), "materials": k.materials, "saturation": k.saturation})))
    });
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn the_world_stands_still_from_frame_to_frame_or_the_freeze_is_refused_with_the_reason() {
    hold(ASKED, "freezes", 5, |a| {
        let data = tables(&json!({"freeze": a.at(0)}));
        Ok(json!(spans::freezes(&data, a.at(1).as_f64().unwrap(), a.at(2).as_i64().unwrap())?))
    });
}
