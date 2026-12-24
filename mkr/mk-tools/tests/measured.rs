//! What the tools read off sound and pictures whose answers are known: the loudness and the booms of a mix, the hits of a
//! drum kit, the sizes and gaps of surfaces in an image.

use std::f64::consts::TAU;

use glam::DVec3;
use mk_tools::master;
use mk_tools::pixmap::{Camera, Geometry, Map};
use mk_tools::timeline::hits::{Clip, Hit, Kind, Lane, Lanes, gap_lane, lanes};
use mk_tools::timeline::stems::Stems;
use serde_json::{Map as Object, Value, json};

const SR: usize = 48000;

fn sound(seconds: f64, sr: usize, at: impl Fn(f64) -> f64) -> Vec<f64> {
    (0..(seconds * sr as f64) as usize).map(|i| at(i as f64 / sr as f64)).collect()
}

/// A tone that starts at `on` and dies away.
fn struck(t: f64, on: f64, hz: f64, decay: f64) -> f64 {
    if t < on { 0.0 } else { (-(t - on) / decay).exp() * (TAU * hz * (t - on)).sin() }
}

/// Booms at 100 Hz on 1, 2 and 3 s under a quiet high tone.
fn mix(gain: f64) -> Vec<Vec<f64>> {
    let x = sound(4.5, SR, |t| {
        gain * (0.05 * (TAU * 8000.0 * t).sin() + [1.0, 2.0, 3.0].iter().map(|h| 0.6 * struck(t, *h, 100.0, 0.15)).sum::<f64>())
    });
    vec![x.clone(), x]
}

fn booms() -> Object<String, Value> {
    json!({"808": [1.0, 2.0, 3.0]}).as_object().unwrap().clone()
}

fn asked(v: Value) -> toml::Value {
    toml::Value::try_from(v).unwrap()
}

#[test]
fn the_loudness_is_the_standard_s() {
    let tone = sound(4.0, SR, |t| 0.1 * (TAU * 997.0 * t).sin());
    let silent = vec![0.0; tone.len()];
    let both = master::loudness(&[tone.clone(), tone.clone()], SR).unwrap();
    let one = master::loudness(&[tone, silent], SR).unwrap();
    assert!((both + 20.0).abs() < 0.05 && (one + 23.01).abs() < 0.05, "{both} {one}");
}

#[test]
fn a_mastered_mix_is_as_loud_as_asked_under_its_ceiling_and_its_booms_reach_a_phone() {
    let x = mix(1.0);
    let (calm, _) = master::master(&x, SR, &booms(), &asked(json!({"loudness": -14.0}))).unwrap();
    let loud = master::loudness(&calm, SR).unwrap();
    assert!((loud + 14.0).abs() < 0.05, "{loud}");
    let times = [(1.0, 1.0), (2.0, 1.0), (3.0, 1.0)];
    let (before, after) = (master::boom_contrast(&x, SR, &times).unwrap(), master::boom_contrast(&calm, SR, &times).unwrap());
    assert!(before < 2.0 && after > before + 5.0, "{before} {after}");
    let (hot, _) = master::master(&mix(3.0), SR, &booms(), &asked(json!({"loudness": -6.0, "ceiling": -1.0}))).unwrap();
    let peak = hot.iter().flatten().fold(0.0, |a: f64, v| a.max(v.abs()));
    assert!(peak <= 10f64.powf(-1.0 / 20.0) + 1e-9, "{peak}");
}

#[test]
fn bad_mastering_is_refused_with_the_reason() {
    let two = json!({"808": [1.0], "snare": [2.0]}).as_object().unwrap().clone();
    let silence = vec![vec![0.0; SR]; 2];
    for (cfg, hits, want) in [
        (json!({"lanes": "808"}), &booms(), "unknown key 'lanes'"),
        (json!({"lane": "kick"}), &two, "no such lane (have 808, snare)"),
        (json!({"duck": "lots"}), &booms(), "duck = 'lots': a number"),
        (json!({"ceiling": 1.0}), &booms(), "ceiling at most 0 dBFS"),
        (json!("hard"), &booms(), "a table of"),
    ] {
        let said = format!("{:#}", master::master(&silence, SR, hits, &asked(cfg)).unwrap_err());
        assert!(said.contains(want), "{said}\nnot {want}");
    }
}

/// The hits lie on `want`, each within `within` seconds.
fn on(name: &str, got: &[Hit], want: &[f64], within: f64) {
    let t: Vec<f64> = got.iter().map(|h| h.t).collect();
    assert!(t.len() == want.len() && t.iter().zip(want).all(|(a, b)| (a - b).abs() < within), "{name}: {t:?}\nnot {want:?}");
}

#[test]
fn each_drum_has_its_own_hits_and_a_stop_its_length() {
    let sr = mk_tools::timeline::signal::SR as usize;
    let at = |from: f64, n: usize| -> Vec<f64> { (0..n).map(|i| from + i as f64).collect() };
    let (kicks, snares) = (at(0.5, 7), at(1.0, 6));
    let hats: Vec<f64> = (0..13).map(|i| 0.75 + 0.5 * i as f64).collect();
    let drums: Vec<f32> = sound(8.0, sr, |t| {
        let all = |on: &[f64], hz: &[f64], decay: f64| -> f64 {
            on.iter().map(|o| hz.iter().map(|f| struck(t, *o, *f, decay)).sum::<f64>()).sum()
        };
        0.8 * all(&kicks, &[60.0], 0.12)
            + 0.2 * all(&snares, &[230.0, 330.0, 470.0, 610.0, 790.0], 0.06)
            + 0.1 * all(&hats, &[8300.0, 9700.0, 11300.0], 0.03)
    })
    .iter()
    .map(|v| *v as f32)
    .collect();
    let stereo = [drums.clone(), drums.clone()];
    let none = [vec![0.0; drums.len()], vec![0.0; drums.len()]];
    let stems = Stems([stereo.clone(), none.clone(), none.clone(), none]);
    let want = Lanes(Lanes::default().0.into_iter().filter(|l| l.kind == Kind::Onsets).collect());
    let clip = Clip { pre: 0.0, duration: 8.0 };
    let got = lanes(&stems, &stereo, clip, &want).unwrap();
    for (lane, hits) in want.0.iter().zip(&got) {
        let on_ = match lane.name.as_str() { "kick" => &kicks, "snare" => &snares, "hat" => &hats, n => panic!("{n}") };
        on(&lane.name, hits, on_, 0.01);
    }
    let tone: Vec<f32> = sound(6.0, sr, |t| if (3.0..3.15).contains(&t) { 0.0 } else { 0.5 * (TAU * 200.0 * t).sin() })
        .iter()
        .map(|v| *v as f32)
        .collect();
    let stop = gap_lane(&tone, 10.0, 0.08, Clip { pre: 1.0, duration: 5.0 }).unwrap();
    assert!(stop.len() == 1 && (stop[0].t - 2.0).abs() < 0.03 && (stop[0].dur.unwrap() - 0.15).abs() < 0.04, "{stop:?}");
}

#[test]
fn a_bad_lane_is_refused_with_its_form() {
    for (text, kind, want) in
        [("clap=drums", Kind::Onsets, "NAME=STEM:LO-HI"), ("x=piano:1-2", Kind::Onsets, "piano"), ("b=bass:12", Kind::Gaps, "DROP_DB")]
    {
        let said = format!("{:#}", Lane::parse(text, kind).unwrap_err());
        assert!(said.contains(want), "{said}");
    }
}

/// A camera 4 m in front of the origin, 1 m up, looking along +y.
fn camera(w: usize, h: usize) -> Camera {
    let matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -4.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]];
    Camera::new(json!({"matrix": matrix, "type": "PERSP", "lens": 50.0, "sensor": [36.0, 24.0], "fit": "AUTO", "shift": [0, 0],
        "ortho_scale": 6.0, "clip_start": 0.01, "size": [w, h]}))
    .unwrap()
}

/// Four-sided faces, each an object and a material of its own name.
fn faces(all: &[([[f64; 3]; 4], &str)]) -> Geometry {
    let mut names: Vec<String> = all.iter().map(|a| a.1.to_string()).collect();
    names.sort();
    names.dedup();
    let posed: Vec<DVec3> = all.iter().flat_map(|a| a.0.map(DVec3::from)).collect();
    let two = |f: &dyn Fn(usize) -> i32| (0..2 * all.len()).map(|t| f(t / 2)).collect::<Vec<i32>>();
    let of = two(&|f| names.iter().position(|n| n == all[f].1).unwrap() as i32);
    Geometry {
        rest: posed.clone(),
        posed,
        tris: (0..all.len() as u32).flat_map(|f| [[4 * f, 4 * f + 1, 4 * f + 2], [4 * f, 4 * f + 2, 4 * f + 3]]).collect(),
        object: of.clone(),
        material: of,
        face: two(&|f| f as i32),
        objects: names.clone(),
        materials: names,
    }
}

fn upright(x: [f64; 2], z: [f64; 2], y: f64, name: &str) -> ([[f64; 3]; 4], &str) {
    ([[x[0], y, z[0]], [x[1], y, z[0]], [x[1], y, z[1]], [x[0], y, z[1]]], name)
}

fn pixel(cam: &Camera, p: [f64; 3]) -> [i64; 2] {
    let (at, _) = cam.project(p.into());
    [at.x as i64, at.y as i64]
}

#[test]
fn what_is_nearest_is_what_a_pixel_shows() {
    let (near, far) = (upright([-0.5, 0.5], [0.5, 1.5], -1.0, "near"), upright([-1.0, 1.0], [0.0, 2.0], 1.0, "far"));
    for order in [[near, far], [far, near]] {
        let map = Map::make(faces(&order), camera(200, 150));
        let front = map.at(pixel(&map.camera, [0.0, -1.0, 1.0])).unwrap();
        assert!(front["material"] == "near" && (front["depth"].as_f64().unwrap() - 3.0).abs() < 1e-3, "{front}");
        assert_eq!(map.at(pixel(&map.camera, [0.9, 1.0, 1.9])).unwrap()["material"], "far");
    }
}

#[test]
fn a_floor_that_runs_behind_the_camera_fills_the_picture_up_to_the_horizon() {
    let floor = [[-1e3, -1e3, 0.0], [1e3, -1e3, 0.0], [1e3, 1e3, 0.0], [-1e3, 1e3, 0.0]];
    let map = Map::make(faces(&[(floor, "floor")]), camera(200, 150));
    let wrong = (0..200 * 150).filter(|i| (map.tri[*i] >= 0) != (*i >= 200 * 75)).count();
    assert_eq!(wrong, 0);
}

#[test]
fn a_strip_and_a_gap_are_measured_in_centimetres() {
    let geo = faces(&[
        upright([-0.6, -0.2], [0.0, 2.0], 0.0, "slab"),
        upright([0.2, 0.6], [0.0, 2.0], 0.0, "slab"),
        upright([-0.6, 0.6], [1.2, 1.4], -0.01, "strip"),
    ]);
    let map = Map::make(geo, camera(400, 300));
    let [x, _] = pixel(&map.camera, [0.4, -0.01, 1.3]);
    let strip = &map.edges("strip", &[x as usize], None).unwrap()[0];
    assert!((strip["cm"].as_f64().unwrap() - 20.0).abs() < 1.0, "{strip}");
    let [_, y] = pixel(&map.camera, [0.0, 0.0, 0.6]);
    let gaps = map.gaps(&[y as usize], None, None).unwrap()[0]["gaps"].clone();
    let one = gaps.as_array().unwrap();
    assert!(one.len() == 1 && (one[0]["cm"].as_f64().unwrap() - 40.0).abs() < 1.5, "{gaps}");
    let said = format!("{:#}", map.edges("knit", &[x as usize], None).unwrap_err());
    assert!(said.contains("it has: slab, strip"), "{said}");
}
