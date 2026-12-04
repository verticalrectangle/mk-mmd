#![cfg(feature = "nla")]
//! `nla` against Blender's evaluated datablocks: the cases `tests/blender/nla_cases.py` wrote (objects, pose bones
//! and shape keys animated through NLA strips, read frame by frame).

mod common;

use std::collections::HashMap;

use mkr_rig::nla::{
    action_range, default_of, ActionLayer, Blend, Controls, Extrapolation, Mix, Plan, Stack, Strip, Track,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Channel {
    path: String,
    index: usize,
    stored: f64,
    default: Option<f64>,
}

#[derive(Deserialize)]
struct Curve {
    path: String,
    index: usize,
    extrapolation: String,
    keys: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
struct Anim {
    action: Option<String>,
    blend: String,
    influence: f64,
    extrapolation: String,
    use_nla: bool,
    use_tweak_mode: bool,
}

#[derive(Deserialize)]
struct CaseStrip {
    #[serde(rename = "type")]
    kind: String,
    action: Option<String>,
    frame_start: f64,
    frame_end: f64,
    action_frame_start: f64,
    action_frame_end: f64,
    scale: f64,
    repeat: f64,
    blend_type: String,
    extrapolation: String,
    blend_in: f64,
    blend_out: f64,
    use_animated_influence: bool,
    use_animated_time: bool,
    use_animated_time_cyclic: bool,
    use_reverse: bool,
    mute: bool,
    controls: HashMap<String, Vec<(f64, f64)>>,
}

#[derive(Deserialize)]
struct CaseTrack {
    mute: bool,
    solo: bool,
    strips: Vec<CaseStrip>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    channels: Vec<Channel>,
    actions: HashMap<String, Vec<Curve>>,
    anim: Anim,
    tracks: Vec<CaseTrack>,
    frames: Vec<f64>,
    values: Vec<Vec<Number>>,
}

/// A value as the cases write it: a number, or "nan", "inf", "-inf".
#[derive(Deserialize)]
#[serde(untagged)]
enum Number {
    Finite(f64),
    Other(String),
}

impl Number {
    fn get(&self) -> f64 {
        match self {
            Number::Finite(x) => *x,
            Number::Other(s) => s.parse().unwrap(),
        }
    }
}

#[derive(Deserialize)]
struct File {
    cases: Vec<Case>,
}

fn groups() -> Vec<(String, Vec<Case>)> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/nla");
    let mut out: Vec<(String, Vec<Case>)> = common::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| {
            let f: File = serde_json::from_str(&common::read_to_string(&p).unwrap()).unwrap();
            (p.file_stem().unwrap().to_string_lossy().into_owned(), f.cases)
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// A number of the cases as the 32-bit float Blender holds (the cases write the shortest text that gives it back).
fn exact(x: f64) -> f64 {
    x as f32 as f64
}

/// A curve of linear keys at `frame` with its extrapolation (the cases' actions are all linear).
fn linear(c: &Curve, frame: f64) -> f64 {
    let k = &c.keys;
    let n = k.len();
    let line = |a: (f64, f64), b: (f64, f64)| a.1 + (b.1 - a.1) * (frame - a.0) / (b.0 - a.0);
    if frame <= k[0].0 {
        return if c.extrapolation == "LINEAR" && n > 1 { line(k[0], k[1]) } else { k[0].1 };
    }
    if frame >= k[n - 1].0 {
        return if c.extrapolation == "LINEAR" && n > 1 { line(k[n - 2], k[n - 1]) } else { k[n - 1].1 };
    }
    let i = k.partition_point(|x| x.0 <= frame) - 1;
    line(k[i], k[i + 1])
}

/// The stack of a case, and per strip (and the action last) its curve of each channel.
struct Built<'a> {
    stack: Stack,
    /// `curves[track][strip][channel]`; the action as one more track of one strip.
    curves: Vec<Vec<Vec<Option<&'a Curve>>>>,
    /// Per strip its `influence` and `strip_time` curves' recorded values by frame (as 32-bit floats: the cases' frames
    /// are Blender's 32-bit times).
    controls: Vec<Vec<[HashMap<u32, f64>; 2]>>,
}

fn build(c: &Case) -> Built<'_> {
    let find = |action: &Option<String>| -> Vec<Option<&Curve>> {
        let curves = action.as_ref().map(|a| &c.actions[a]);
        c.channels
            .iter()
            .map(|ch| curves.and_then(|cs| cs.iter().find(|k| k.path == ch.path && k.index == ch.index)))
            .collect()
    };
    let mut tracks = Vec::new();
    let mut curves = Vec::new();
    let mut controls = Vec::new();
    for t in &c.tracks {
        let mut strips = Vec::new();
        let mut tc = Vec::new();
        let mut tctl = Vec::new();
        for s in &t.strips {
            Strip::check(&s.kind, &[]).unwrap();
            strips.push(Strip {
                frame_start: exact(s.frame_start),
                frame_end: exact(s.frame_end),
                action_start: exact(s.action_frame_start),
                action_end: exact(s.action_frame_end),
                scale: exact(s.scale),
                repeat: exact(s.repeat),
                blend: Blend::from_blender(&s.blend_type).unwrap(),
                extrapolation: Extrapolation::from_blender(&s.extrapolation).unwrap(),
                blend_in: exact(s.blend_in),
                blend_out: exact(s.blend_out),
                animated_influence: s.use_animated_influence,
                animated_time: s.use_animated_time,
                animated_time_cyclic: s.use_animated_time_cyclic,
                reverse: s.use_reverse,
                mute: s.mute,
            });
            tc.push(find(&s.action));
            let table = |name: &str| -> HashMap<u32, f64> {
                s.controls.get(name).map(|v| v.iter().map(|&(f, x)| ((f as f32).to_bits(), x)).collect()).unwrap_or_default()
            };
            tctl.push([table("influence"), table("strip_time")]);
        }
        tracks.push(Track { strips, mute: t.mute, solo: t.solo });
        curves.push(tc);
        controls.push(tctl);
    }
    let action = c.anim.action.as_ref().map(|a| ActionLayer {
        blend: Blend::from_blender(&c.anim.blend).unwrap(),
        influence: exact(c.anim.influence),
        extrapolation: Extrapolation::from_blender(&c.anim.extrapolation).unwrap(),
        range: action_range(c.actions[a].iter().map(|k| (exact(k.keys[0].0), exact(k.keys[k.keys.len() - 1].0)))).unwrap(),
    });
    curves.push(vec![find(&c.anim.action)]);
    let stack = Stack::new(tracks, action, c.anim.use_nla, c.anim.use_tweak_mode).unwrap();
    Built { stack, curves, controls }
}

/// Every case's every channel on every frame within 2e-5 of Blender's.
#[test]
fn agrees_with_blender() {
    let mut total = 0;
    let mut report = Vec::new();
    let mut failures = Vec::new();
    for (group, cases) in groups() {
        let (mut worst, mut worst_name, mut values) = (0.0f64, String::new(), 0);
        for c in &cases {
            let b = build(c);
            let n = c.channels.len();
            // Quaternion components grouped by path: the index of their channels, w x y z.
            let quat_of = |i: usize| Mix::of_path(&c.channels[i].path) == Mix::Quaternion;
            let keyed = |i: usize| {
                let action_keys = b.curves[b.stack.tracks().len()][0][i].is_some();
                b.stack.writes(action_keys, |t, s| b.curves[t][s][i].is_some())
            };
            let writes: Vec<bool> = (0..n)
                .map(|i| {
                    if quat_of(i) && b.stack.nla() {
                        (0..n).filter(|&j| c.channels[j].path == c.channels[i].path).any(keyed)
                    } else {
                        keyed(i)
                    }
                })
                .collect();
            let mut plan = Plan::default();
            for (fi, frame) in c.frames.iter().map(|&f| exact(f)).enumerate() {
                let ctl = |t: usize, s: usize, f: f64| {
                    let [infl, time] = &b.controls[t][s];
                    let get = |m: &HashMap<u32, f64>, what| {
                        let v = m.get(&(f as f32).to_bits()).copied();
                        assert!(m.is_empty() || v.is_some(), "{}: no {what} control recorded at {f}", c.name);
                        v
                    };
                    Controls { influence: get(infl, "influence"), time: get(time, "time") }
                };
                b.stack.plan(frame, ctl, &mut plan);
                let at = |l: &mkr_rig::nla::Layer, i: usize| b.curves[l.track][l.strip][i].map(|k| linear(k, l.action_frame));
                for i in 0..n {
                    let ch = &c.channels[i];
                    let got = if !writes[i] {
                        ch.stored
                    } else if quat_of(i) {
                        let comp: Vec<usize> = (0..4)
                            .map(|k| (0..n).find(|&j| c.channels[j].path == ch.path && c.channels[j].index == k).unwrap())
                            .collect();
                        let q = plan.quaternion(|l| std::array::from_fn(|k| at(l, comp[k])));
                        q[ch.index]
                    } else {
                        let default = default_of(&ch.path, ch.index).or(ch.default).unwrap();
                        plan.value(default, Mix::of_path(&ch.path), |l| at(l, i))
                    };
                    let want = c.values[fi][i].get();
                    let d = if got.is_nan() && want.is_nan() { 0.0 } else { (got - want).abs() };
                    values += 1;
                    if !(d <= worst) {
                        worst = d;
                        worst_name = format!("{} {}[{}] at {frame}", c.name, ch.path, ch.index);
                    }
                    if !(d <= 2e-5) && failures.len() < 40 {
                        failures.push(format!(
                            "{group}/{}: {}[{}] at {frame}: got {got}, Blender {want}",
                            c.name, ch.path, ch.index
                        ));
                    }
                }
            }
        }
        total += cases.len();
        report.push(format!("{group}: {} cases, {values} values, largest difference {worst:.2e} ({worst_name})", cases.len()));
    }
    println!("{}", report.join("\n"));
    assert!(total > 0);
    assert!(failures.is_empty(), "{} values off:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn not_implemented_is_named() {
    for kind in ["TRANSITION", "META", "SOUND"] {
        let e = Strip::check(kind, &[]).unwrap_err().to_string();
        assert!(e.contains(kind), "{e}");
    }
    assert!(Strip::check("CLIP", &["NOISE"]).unwrap_err().to_string().contains("NOISE"));
    assert!(Stack::new(vec![], None, true, true).unwrap_err().to_string().contains("tweak"));
}
