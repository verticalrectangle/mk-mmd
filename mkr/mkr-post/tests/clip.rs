//! The clip reader (fx/clip.rs) gives a clip's frame by its own timestamp, whatever it read before: a lossless clip
//! whose frames carry their number in their luma, B-frames, a slot its timestamps skip, read in a jumbled order (each
//! jump back or far ahead a new ffmpeg seeking there, the rest read on).

use std::io::Write;
use std::process::{Command, Stdio};

use mkr_post::fx::clip::{self, Source};

#[test]
fn a_clip_frame_is_the_one_its_timestamp_puts_there_from_any_start() {
    if Command::new("ffmpeg").arg("-version").output().is_err() || Command::new("ffprobe").arg("-version").output().is_err() {
        eprintln!("no ffmpeg: skipped");
        return;
    }
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("numbered_gap.mp4");
    let (w, h, n) = (64u32, 48u32, 90u32);
    let mut raw = Vec::new();
    for k in 0..n {
        raw.extend(std::iter::repeat_n(16 + 2 * k as u8, (w * h) as usize));
        raw.extend(std::iter::repeat_n(128u8, (w * h / 2) as usize));
    }
    // frame k at k / 30 s, from frame 40 on a slot later: no frame at 40 / 30 s
    let mut ff = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", &format!("{w}x{h}"), "-r", "30",
               "-i", "-", "-vf", "setpts=N/30/TB+gte(N\\,40)/30/TB", "-fps_mode", "passthrough", "-c:v", "libx264",
               "-qp", "0", "-g", "30", "-bf", "3", "-pix_fmt", "yuv420p", "-video_track_timescale", "30"])
        .arg(&path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    ff.stdin.take().unwrap().write_all(&raw).unwrap();
    assert!(ff.wait().unwrap().success());
    let src = Source {
        path: path.to_string_lossy().into(), pix: "yuv420p".into(), size: [w, h], depth: 8, sub: [2, 2], full: false,
        kr: 0.2126, kb: 0.0722, start: 0.0, fps: 30.0, count: n, vaapi: None, loose: false,
    };
    let shown = |i: u32| if i < 40 { i } else { i - 1 };   // slot 40 shows frame 39 still; after it each a frame later
    for i in [60, 41, 44, 40, 39, 3, 88, 42, 0, 75, 76, 41, 89, 1, 2] {
        let f = clip::read(&src, i).unwrap();
        assert_eq!(f.len(), src.frame_bytes());
        assert_eq!(f[0] as u32, 16 + 2 * shown(i), "clip index {i}");
    }
}
