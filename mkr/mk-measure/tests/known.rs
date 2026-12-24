//! Each measure on a small clip the test makes itself, whose answer is known.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use clap::{Args as _, FromArgMatches};
use mk_measure::{Args, run};
use serde_json::Value;

/// A picture of 9 x 16 spots of 20 pixels, 60 a second.
const SPOT: usize = 20;
const W: usize = 9 * SPOT;
const H: usize = 16 * SPOT;

fn there() -> bool {
    let there = ["ffmpeg", "ffprobe"].iter().all(|c| Command::new(c).arg("-version").output().is_ok());
    if !there {
        eprintln!("no ffmpeg: skipped");
    }
    there
}

fn place(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

/// Encodes `n` frames of RGB, frame `f` drawn by `draw`; `sound` is stereo at 48 kHz.
fn clip(name: &str, [w, h]: [usize; 2], fps: usize, n: usize, sound: &[f32], draw: impl Fn(usize, &mut [u8])) -> PathBuf {
    let path = place(name);
    let heard = place(&format!("{name}.f32"));
    std::fs::write(&heard, sound.iter().flat_map(|v| [v.to_le_bytes(), v.to_le_bytes()].concat()).collect::<Vec<u8>>()).unwrap();
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &fps.to_string(), "-i", "-"]);
    if !sound.is_empty() {
        c.args(["-f", "f32le", "-ar", "48000", "-ac", "2", "-i"]).arg(&heard).args(["-c:a", "pcm_s16le"]);
    }
    c.args(["-c:v", "libx264", "-preset", "ultrafast", "-crf", "4", "-bf", "2", "-g", "250", "-pix_fmt", "yuv420p"]).arg(&path);
    let mut child = c.stdin(Stdio::piped()).spawn().unwrap();
    let mut pipe = child.stdin.take().unwrap();
    let mut px = vec![0; w * h * 3];
    for f in 0..n {
        draw(f, &mut px);
        pipe.write_all(&px).unwrap();
    }
    drop(pipe);
    assert!(child.wait().unwrap().success());
    path
}

fn fill(px: &mut [u8], w: usize, [x0, y0, x1, y1]: [usize; 4], colour: [u8; 3]) {
    for y in y0..y1 {
        px[(y * w + x0) * 3..(y * w + x1) * 3].as_chunks_mut::<3>().0.fill(colour);
    }
}

/// Runs a measure as the command line would; its report and whether it holds the limit.
fn ask(said: &[&str]) -> (Value, bool) {
    let found = Args::augment_args(clap::Command::new("video")).get_matches_from([&["video"], said].concat());
    let answer = run(Args::from_arg_matches(&found).unwrap()).unwrap();
    (answer.report, answer.ok)
}

/// The report on two seconds of a patch of `size` spots that goes between two colours `times` a second.
fn flashing(name: &str, size: [usize; 2], times: usize, colours: [[u8; 3]; 2]) -> (Value, bool) {
    let path = clip(name, [W, H], 60, 120, &[], |f, px| {
        px.fill(60);
        fill(px, W, [0, 0, size[0] * SPOT, size[1] * SPOT], colours[f / (30 / times) % 2]);
    });
    ask(&["flashes", path.to_str().unwrap()])
}

const DARK_LIGHT: [[u8; 3]; 2] = [[20; 3], [220; 3]];

#[test]
fn a_patch_reads_as_many_flashes_as_it_makes() {
    if !there() {
        return;
    }
    // 45 of 144 spots: over a quarter of the picture
    for times in [3, 5] {
        let (r, ok) = flashing(&format!("patch_{times}.mp4"), [9, 5], times, DARK_LIGHT);
        assert_eq!(r["picture"]["worst"], times as f64, "{r}");
        assert_eq!(r["phone"]["worst"], times as f64, "{r}");
        assert_eq!(r["red"]["picture"]["worst"], 0.0, "{r}");
        assert_eq!(ok, times <= 3);
    }
}

#[test]
fn a_patch_under_an_areas_threshold_is_not_counted_there() {
    if !there() {
        return;
    }
    // 27 spots: under a quarter of the picture, over a quarter of a field
    let (r, ok) = flashing("strip.mp4", [9, 3], 5, DARK_LIGHT);
    assert_eq!((&r["picture"]["worst"], &r["phone"]["worst"], ok), (&0.0.into(), &5.0.into(), true), "{r}");
    // 9 spots: under both
    let (r, _) = flashing("spot.mp4", [3, 3], 5, DARK_LIGHT);
    assert_eq!((&r["picture"]["worst"], &r["phone"]["worst"]), (&0.0.into(), &0.0.into()), "{r}");
}

#[test]
fn light_on_light_is_no_flash() {
    if !there() {
        return;
    }
    // relative luminance 0.84 and 1.0: over 0.1 apart, the darker one not under 0.8
    let (r, _) = flashing("light.mp4", [9, 16], 5, [[236; 3], [255; 3]]);
    assert_eq!(r["picture"]["worst"], 0.0, "{r}");
}

#[test]
fn a_saturated_red_is_counted_by_the_red_measure_alone_when_the_light_stays() {
    if !there() {
        return;
    }
    // a red and a grey of the same relative luminance, 0.12
    let (r, ok) = flashing("red.mp4", [9, 5], 5, [[200, 0, 0], [98; 3]]);
    assert_eq!(r["picture"]["worst"], 0.0, "{r}");
    assert_eq!(r["red"]["picture"]["worst"], 5.0, "{r}");
    assert!(!ok, "red flashes break the limit too");
}

#[test]
fn a_click_shows_at_the_join_it_is_at() {
    if !there() {
        return;
    }
    // three rounds of two seconds; the last starts at the other end of the wave
    let wave = |i: usize| 0.3 * ((i % 480) as f32 * std::f32::consts::TAU / 480.0).cos() * if i < 4 * 48000 { 1.0 } else { -1.0 };
    let sound: Vec<f32> = (0..6 * 48000).map(wave).collect();
    let path = clip("loop.mov", [32, 32], 10, 60, &sound, |_, px| px.fill(90));
    let (r, _) = ask(&["loop", path.to_str().unwrap()]);
    let step = |j: usize| r["joins"][j]["step"].as_f64().unwrap();
    let usual = r["joins"][1]["usual_step"].as_f64().unwrap();
    assert!((usual - 0.3 * std::f64::consts::TAU / 480.0).abs() < 2e-4, "{r}");
    assert!(step(0) <= usual && (step(1) - 0.6).abs() < 1e-3, "{r}");
    assert_eq!(r["samples"], r["samples_of_the_picture"]);
    // one round against itself: a wave that ends where it starts
    let path = clip("round.mov", [32, 32], 10, 20, &sound[..2 * 48000], |_, px| px.fill(90));
    let (r, _) = ask(&["loop", path.to_str().unwrap(), "--rounds", "1"]);
    assert!(r["joins"][0]["step"].as_f64().unwrap() <= usual, "{r}");
}

#[test]
fn a_still_is_the_frame_asked_for() {
    if !there() {
        return;
    }
    // ten blocks carry the frame's number in black and white; frames far apart are read by runs of their own
    let (w, h) = (160, 32);
    let path = clip("numbers.mp4", [w, h], 60, 700, &[], |f, px| {
        (0..10).for_each(|b| fill(px, w, [b * 16, 0, b * 16 + 16, h], [if f >> b & 1 == 1 { 235 } else { 20 }; 3]));
    });
    let out = place("stills");
    let video = path.to_str().unwrap();
    let wanted = [0, 7, 299, 300, 655, 699];
    let spec = wanted.map(|f| f.to_string()).join(",");
    ask(&["stills", video, "--frames", &spec, "--out", out.to_str().unwrap()]);
    let number = |x0: usize, y: usize, px: &image::RgbImage| {
        (0..10).filter(|b| px.get_pixel((x0 + b * 16 + 8) as u32, y as u32)[0] > 128).map(|b| 1 << b).sum::<usize>()
    };
    for f in wanted {
        let px = image::open(out.join(format!("frame_{f:05}.png"))).unwrap().to_rgb8();
        assert_eq!((px.width() as usize, number(0, 16, &px)), (w, f));
    }
    // round a loop's join the frames go on at the other end
    let sheet = place("around.png");
    ask(&["stills", video, "--around", "0", "--width", "160", "--columns", "4", "--out", sheet.to_str().unwrap()]);
    let px = image::open(sheet).unwrap().to_rgb8();
    assert_eq!([0, 1, 2, 3].map(|k| number(k * (w + 4), 30, &px)), [690, 699, 0, 10]);
}

#[test]
fn two_videos_differ_where_a_patch_was_put_in() {
    if !there() {
        return;
    }
    let draw = |patch: bool| {
        move |f: usize, px: &mut [u8]| {
            px.fill(100);
            if patch && (10..15).contains(&f) {
                fill(px, W, [40, 40, 80, 80], [200; 3]);
            }
        }
    };
    let (a, b) = (clip("with.mp4", [W, H], 60, 40, &[], draw(true)), clip("without.mp4", [W, H], 60, 40, &[], draw(false)));
    let (r, _) = ask(&["compare", a.to_str().unwrap(), b.to_str().unwrap()]);
    assert_eq!(r["differ"].as_array().unwrap().len(), 1, "{r}");
    assert_eq!((&r["differ"][0]["from"], &r["differ"][0]["to"]), (&10.into(), &14.into()), "{r}");
    let share = r["differ"][0]["share"].as_f64().unwrap();
    assert!((share - (40.0 * 40.0) / (W * H) as f64).abs() < 0.003, "{r}");
}
