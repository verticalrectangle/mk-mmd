//! Pictures whose answer is known, drawn on the graphics card: what stays in colour, what turns to its negative, where a
//! light streaks. Without a card nothing is drawn and nothing is said to be wrong.

use std::path::{Path, PathBuf};

use mkr_post::engine::{Engine, Files, read};
use mkr_post::gpu::Gpu;
use mkr_post::job::{Job, Setup};
use serde_json::{Value, json};

const W: u32 = 192;
const H: u32 = 108;

struct Desk {
    at: PathBuf,
    engine: Engine,
}

impl Desk {
    /// An engine with a grade that changes nothing but the saturation; None without a card.
    fn new(name: &str, saturation: f64, keep_delta: f64) -> Option<Desk> {
        let at = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        std::fs::create_dir_all(&at).unwrap();
        let gpu = Gpu::new().inspect_err(|e| eprintln!("no graphics card, skipped: {e:#}")).ok()?;
        let flat = |file: &str, v: f32| {
            let path = at.join(file);
            std::fs::write(&path, v.to_le_bytes().repeat((W * H) as usize)).unwrap();
            path
        };
        let lut: Vec<f32> = (0..256).map(|v| v as f32 / 255.0).collect();
        let setup: Setup = serde_json::from_value(json!({
            "size": [W, H], "screen": "over", "lut": lut, "vignette": flat("vignette", 1.0),
            "grain": {"file": flat("grain", 0.0), "count": 1, "amount": 0.0},
            "grade": {"saturation": saturation, "keep_delta": keep_delta, "pivot": 0.5, "contrast": 1.0, "split": null, "floor": null},
        }))
        .unwrap();
        Some(Desk { engine: Engine::new(gpu, setup).unwrap(), at })
    }

    fn png(&self, file: &str, at: impl Fn(u32, u32) -> [u8; 4]) -> PathBuf {
        let path = self.at.join(file);
        let mut e = png::Encoder::new(std::fs::File::create(&path).unwrap(), W, H);
        e.set_color(png::ColorType::Rgba);
        e.set_depth(png::BitDepth::Eight);
        let px: Vec<u8> = (0..W * H).flat_map(|i| at(i % W, i / W)).collect();
        e.write_header().unwrap().write_image_data(&px).unwrap();
        path
    }

    /// The finished picture of a job, asked at a pixel.
    fn draw(&self, job: Value) -> impl Fn(u32, u32) -> [i32; 3] {
        let job: Job = serde_json::from_value(job).unwrap();
        let inputs = read(&job, W, H, &self.engine.gpu.device, &Files).unwrap();
        let rgb = self.engine.run(&job, inputs).unwrap().rgb;
        move |x, y| [0, 1, 2].map(|c| rgb[((y * W + x) * 3 + c) as usize] as i32)
    }
}

fn near(a: [i32; 3], b: [i32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() <= 2)
}

#[test]
fn what_is_kept_stays_in_colour_and_the_rest_goes_grey() {
    let Some(d) = Desk::new("kept", 0.0, 1.0) else { return };
    let picture = d.png("picture.png", |_, _| [200, 60, 60, 255]);
    let keep = d.png("keep.png", |x, _| if x < W / 2 { [255; 4] } else { [0, 0, 0, 255] });
    let at = d.draw(json!({"k": 0, "png": picture, "keep": keep}));
    let grey = at(150, 50);
    assert!(near(at(40, 50), [200, 60, 60]), "{:?}", at(40, 50));
    assert!((grey[0] - grey[1]).abs() <= 1 && (grey[1] - grey[2]).abs() <= 1, "{grey:?}");
}

#[test]
fn negative_type_turns_the_picture_under_its_letters_and_nothing_beside_them() {
    let Some(d) = Desk::new("negative", 1.0, 0.0) else { return };
    let picture = d.png("picture.png", |_, _| [230, 180, 40, 255]);
    let letters = d.png("negative.png", |x, _| [255, 255, 255, if (60..120).contains(&x) { 255 } else { 0 }]);
    let at = d.draw(json!({"k": 0, "png": picture, "negative": letters}));
    assert!(near(at(90, 50), [25, 75, 215]), "{:?}", at(90, 50));
    assert!(near(at(20, 50), [230, 180, 40]) && near(at(150, 50), [230, 180, 40]), "{:?} {:?}", at(20, 50), at(150, 50));
}

#[test]
fn a_lamp_streaks_along_its_row_in_the_lens_s_tint_and_a_dim_light_does_not() {
    let Some(d) = Desk::new("streaks", 1.0, 0.0) else { return };
    let spot = |x: u32, y: u32, at: [u32; 2]| x.abs_diff(at[0]) < 3 && y.abs_diff(at[1]) < 3;
    let picture = d.png("picture.png", |x, y| {
        let v = if spot(x, y, [96, 54]) { 255 } else if spot(x, y, [40, 20]) { 150 } else { 13 };
        [v, v, v, 255]
    });
    let streaks = json!({"op": "streaks", "strength": 0.8, "threshold": 0.88, "length": 0.15, "core": 0.02, "tint": [0.6, 0.81, 0.85],
        "mix": 0.75, "cap": 1.0});
    let at = d.draw(json!({"k": 0, "png": picture, "ops": [streaks]}));
    let (left, right) = (at(76, 54), at(115, 54));
    assert!(right[1] > 18 && near(left, right), "{left:?} {right:?}");
    assert!(right[1] > right[0] && right[2] > right[0], "{right:?}");
    assert!(near(at(96, 80), [13; 3]) && near(at(55, 20), [13; 3]), "{:?} {:?}", at(96, 80), at(55, 20));
}

#[test]
fn a_layer_written_anew_at_the_same_path_is_seen() {
    let Some(d) = Desk::new("anew", 1.0, 1.0) else { return };
    let picture = d.png("picture.png", |_, _| [40, 40, 40, 255]);
    let draw = |left: bool, colour: [u8; 4]| {
        let layer = d.png("figure.png", |x, _| if (x < W / 2) == left { [255; 4] } else { [0, 0, 0, 255] });
        let plate = d.png("plate.png", |_, _| colour);
        let at = d.draw(json!({"k": 0, "png": picture, "ops": [{"op": "sheet", "figure": {"layer": layer, "plate": plate}, "strength": 1.0}]}));
        [at(40, 50), at(150, 50)]
    };
    let ([red, blue], grey) = ([[200, 60, 60], [60, 60, 200]], [40; 3]);
    let first = draw(true, [200, 60, 60, 255]);
    assert!(near(first[0], red) && near(first[1], grey), "{first:?}");
    let second = draw(false, [60, 60, 200, 255]);
    assert!(near(second[0], grey) && near(second[1], blue), "{second:?}");
}

#[test]
fn what_is_drawn_over_a_kept_picture_is_seen() {
    let Some(d) = Desk::new("over_kept", 1.0, 0.0) else { return };
    let picture = d.png("picture.png", |_, _| [40, 120, 200, 255]);
    let at = d.draw(json!({"k": 0, "png": picture, "ops": [
        {"op": "hold", "key": "was", "frame": 0},
        {"op": "recipe", "files": [], "steps": [{"do": "fill", "to": "out", "color": [0.0, 0.0, 0.0, 1.0]}]},
        {"op": "recipe", "files": [], "steps": [
            {"do": "kept", "key": "was", "frame": 0, "to": "out"},
            {"do": "formula", "to": "out", "area": [0, 0, 50, 50], "code": "return vec4<f32>(old.zyx, 1.0);"}]},
    ]}));
    assert!(near(at(20, 20), [200, 120, 40]), "{:?}", at(20, 20));
    assert!(near(at(120, 80), [40, 120, 200]), "{:?}", at(120, 80));
}

#[test]
fn a_pattern_is_the_same_in_every_cell_of_a_grid() {
    let Some(d) = Desk::new("cells", 1.0, 0.0) else { return };
    let picture = d.png("picture.png", |_, _| [90, 90, 90, 255]);
    let nobody = d.png("nobody.png", |_, _| [0, 0, 0, 255]);
    let (w, h) = (W / 2, H / 2);
    let spiral = json!({"kind": 0, "colors": [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], "mean": [0.5, 0.0, 0.5], "n": 10.0, "tw": 2.0, "q0": 0.1,
                        "center": [f64::from(w) / 2.0 - 0.5, f64::from(h) / 2.0 - 0.5], "unit": h});
    let cell = |i: u32, j: u32| json!({"box": [i * w, j * h, (i + 1) * w, (j + 1) * h], "back": {"pattern": spiral}, "at": [i * w, j * h]});
    let at = d.draw(json!({"k": 0, "png": picture, "ops": [
        {"op": "grid", "figure": {"layer": nobody}, "small": [w, h], "pad": 0, "cells": [cell(0, 0), cell(1, 0), cell(0, 1), cell(1, 1)], "strength": 1.0},
    ]}));
    for (x, y) in (3..w).step_by(17).flat_map(|x| (3..h).step_by(11).map(move |y| (x, y))) {
        let first = at(x, y);
        assert!([at(x + w, y), at(x, y + h), at(x + w, y + h)].into_iter().all(|c| near(c, first)), "({x}, {y})");
    }
    assert!((3..w).any(|x| !near(at(x, 9), at(3, 9))), "the cell is one flat colour");
}
