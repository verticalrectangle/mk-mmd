//! `mk` as a person runs it: what would lose work, a right or a decision when it broke, and shows in no film.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// A folder of the test's own, with its own registry and caches.
struct Desk(PathBuf);

impl Desk {
    fn new(name: &str) -> Desk {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Desk(dir)
    }

    fn write(&self, name: &str, text: &str) {
        let path = self.0.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    /// What `mk ARGS` says and its exit code.
    fn mk(&self, args: &[&str]) -> (Value, i32) {
        let mut mk = Command::new(env!("CARGO_BIN_EXE_mk"));
        mk.args(args).current_dir(&self.0).env("MK_CONFIG", self.0.join("none.toml"));
        let said = mk.env("MK_ASSETS", self.0.join("assets")).env("MK_CACHE", self.0.join("cache")).output().unwrap();
        let text = String::from_utf8_lossy(&said.stdout).into_owned();
        (serde_json::from_str(&text).unwrap_or_else(|e| panic!("{args:?}: {e}: {text}")), said.status.code().unwrap())
    }
}

impl Drop for Desk {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ffmpeg() -> bool {
    let there = Command::new("ffmpeg").arg("-version").output().is_ok();
    if !there {
        eprintln!("no ffmpeg: skipped");
    }
    there
}

/// The first and the last picture of a film or a still, its colour averaged.
fn ends(path: &Path) -> (usize, [u8; 3], [u8; 3]) {
    let raw = Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(path)
        .args(["-vf", "scale=1:1:flags=area", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]).output().unwrap().stdout;
    let of = |p: &[u8]| [p[0], p[1], p[2]];
    (raw.len() / 3, of(&raw[..3]), of(&raw[raw.len() - 3..]))
}

/// A second of silence as a WAV file.
fn silence(path: &Path) {
    let bytes = 2 * 8000u32;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(8000u32.to_le_bytes());
    wav.extend(bytes.to_le_bytes());
    wav.extend(b"\x02\0\x10\0data");
    wav.extend(bytes.to_le_bytes());
    wav.resize(wav.len() + bytes as usize, 0);
    std::fs::write(path, wav).unwrap();
}

#[test]
fn a_new_brief_never_writes_over_a_project() {
    if !ffmpeg() {
        return;
    }
    let desk = Desk::new("brief");
    silence(&desk.0.join("song.wav"));
    let new = ["brief", "new", "film", "--song", "song.wav", "--no-open"];
    let (said, code) = desk.mk(&new);
    assert_eq!((code, &said["seconds"]), (0, &1.0.into()), "{said}");

    let mine = "[project]\nname = 'mine'\nfps = 30\nframe0 = 1\nduration = 1.0\n";
    desk.write("film/mk.toml", mine);
    let (said, code) = desk.mk(&new);
    assert_eq!(code, 2, "{said}");
    assert!(said["error"].as_str().unwrap().contains("is a project already"), "{said}");
    assert_eq!(std::fs::read_to_string(desk.0.join("film/mk.toml")).unwrap(), mine);
}

#[test]
fn what_is_shown_is_credited_though_nobody_listed_it() {
    let desk = Desk::new("credits");
    desk.write("street.mp4", "a clip");
    desk.write("tune.wav", "a song");
    for (file, kind, slug, author) in [("street.mp4", "reference", "street", "Ann Clip"), ("tune.wav", "audio", "tune", "Bo Song")] {
        let (said, code) = desk.mk(&["assets", "add", file, "--kind", kind, "--slug", slug, "--author", author, "--license", "CC-BY-4.0"]);
        assert_eq!(code, 0, "{said}");
    }
    desk.write("film/mk.toml", "[project]\nname = 'film'\nfps = 30\nframe0 = 1\nduration = 1.0\n[[output]]\nname = '16x9'\nsize = [320, 180]\n\
        [credits]\nassets = ['tune']\n[[fx]]\nkind = 'footage'\nfrom = 0.0\nto = 1.0\nclip = 'street'\n");
    let (said, code) = desk.mk(&["assets", "credits", "--project", "film"]);
    assert_eq!(code, 0, "{said}");
    let text = said["text"].as_str().unwrap();
    assert!(text.contains("Ann Clip") && text.contains("Bo Song"), "{text}");
}

#[test]
fn a_bad_review_is_told_all_of_its_faults_at_once() {
    let desk = Desk::new("review");
    desk.write("looks.review.toml", "[review]\ntitle = 'Looks'\n[[question]]\nid = 'a'\nask = 'Which?'\nimages = ['none.png']\n\
        [[question]]\nid = 'a'\nask = 'Again?'\nmodels = [{ label = 'chair', file = 'chair.fbx' }]\n");
    desk.write("chair.fbx", "a chair");
    let (said, code) = desk.mk(&["review", "check", "looks.review.toml"]);
    assert_eq!(code, 2, "{said}");
    let told = said["error"].as_str().unwrap();
    for fault in ["no image none.png", "'a' is used twice", "export this one as .glb"] {
        assert!(told.contains(fault), "{fault}: {told}");
    }
}

/// A film of 40 by 20 pixels, ten frames a second from frame 5, whose frames 7 and 8 alone are drawn, blue.
fn half_drawn(desk: &Desk, seconds: f64) {
    desk.write("mk.toml", &format!("[project]\nname = 't'\nfps = 10\nframe0 = 5\nduration = {seconds}\n[[output]]\nname = 'sq'\n\
        size = [40, 20]\n[post]\nfloor = false\nvignette = 0.0\ngrain = {{ amount = 0.0 }}\n"));
    let dir = desk.0.join("renders/draft/sq");
    std::fs::create_dir_all(&dir).unwrap();
    for f in [7, 8] {
        let drawn = Command::new("ffmpeg").args(["-v", "error", "-f", "lavfi", "-i", "color=0x1e3cc8:s=40x20", "-frames:v", "1"])
            .arg(dir.join(format!("{f:05}.png"))).status().unwrap();
        assert!(drawn.success());
    }
}

const POST: [&str; 5] = ["post", "--preset", "draft", "--encoder", "x264"];

#[test]
fn a_film_with_missing_frames_is_made_only_when_asked() {
    if !ffmpeg() {
        return;
    }
    let desk = Desk::new("gaps");
    half_drawn(&desk, 0.4);
    let (said, code) = desk.mk(&POST);
    assert_eq!(code, 2, "{said}");
    assert!(said["error"].as_str().unwrap().contains("2 frames missing") && !desk.0.join("out").exists(), "{said}");

    let (said, code) = desk.mk(&[&POST[..], &["--allow-gaps"]].concat());
    let made = &said["outputs"]["sq"];
    assert_eq!((code, &made["missing"]), (0, &2.into()), "{said}");
    // a gap at the very start takes the first frame there is
    let (n, first, last) = ends(&desk.0.join("out/t_sq_draft.mp4"));
    assert!(n == 4 && first == last && first[2] > 120 && first[0] < 90, "{n} {first:?} {last:?}");
}

#[test]
fn a_clip_of_one_frame_is_a_picture() {
    if !ffmpeg() {
        return;
    }
    let desk = Desk::new("still");
    half_drawn(&desk, 0.1);
    std::fs::rename(desk.0.join("renders/draft/sq/00007.png"), desk.0.join("renders/draft/sq/00005.png")).unwrap();
    let (said, code) = desk.mk(&POST);
    assert_eq!(code, 0, "{said}");
    let picture = image::open(desk.0.join("out/t_sq_draft.png")).unwrap();
    assert_eq!((picture.width(), picture.height()), (40, 20));
    assert!(!desk.0.join("out/t_sq_draft.mp4").exists());
}
