//! `mk post`: the frames of a render finished (the cut's effects, the frame effects, the screen type, the grade) and
//! encoded with the song. `mk render --post` finishes its frames by the same settings while it draws them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use mk_base::fault::caught;
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr};
use mk_base::{config, np};
use mk_film::cut::spans::{Excerpt, clip_sound, excerpts};
use mk_film::film::{Feed, PostJob, beside, make, stays};
use mk_film::finish::{self, Ask, Counts, Film, Folder, Of};
use mk_film::render::RenderPlan;
use mk_tools::common::{OrUsage, ProjectArg, emit, make_dir, round, shell_words, usage};
use mk_tools::master;
use mkr::run::Draw;
use rayon::prelude::*;
use serde_json::{Map, Value, json};

use crate::film::{self, Around, Scratch};

/// VAAPI's constant quality for the final preset: visually lossless ...
const QP_FINAL: u32 = 10;
/// ... for the others, whose videos are looked at and thrown away ...
const QP_DRAFT: u32 = 18;
/// ... and x264's.
const CRF: u32 = 15;
/// The song at 44.1 or 48 kHz, the nearer to its own.
const RATES: &str = "aformat=sample_rates=44100|48000";
/// BT.709, limited range.
const TAGS: &str = "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv";
const X264_PRESETS: [&str; 10] = ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"];

const HELP: &str = "\
Grade the rendered frames of each output ([post] in mk.toml: contrast, split tone, the palette floor that keeps
shadows off black, halation, vignette, grain) and encode them to <project>/out/<name>_<output>[_<preset>].mp4 (the
preset is left out of the name for `final`) with the audio of [audio] (file, start = song seconds at clip time 0), as
H.264 (yuv420p in BT.709, limited range, and tagged so: what a player takes HD video for; even size) and AAC (at 44.1
or 48 kHz, the nearer to the file's own rate: a 96 kHz master is resampled)
with a 60 ms fade-out at the end ([audio] fade_out, seconds; fade_in, 0 by default, fades the start in: for a clip cut
where a voice is still dying away). With [audio.master] the clip's audio is mastered for
small speakers first (the booms of a lane of [audio] hits get overtones a phone can play, a lifted attack
and the rest of the mix ducked under them; the sub is cut; the loudness is set under a limiter), and the report's
`audio_master` says how far the booms stand out through a phone's speakers before and after. Missing frames are an error
unless --allow-gaps (then the previous frame repeats). The report has each video's path, frames, size and the darkest luma
after the grade (`min_luma`: above 0 when the floor keeps shadows off black). A clip of one frame ([project] duration of
one frame) is a still: each output's graded frame is written as <project>/out/<name>_<output>[_<preset>].png, at its
full size and without sound. `[post] screen = \"over\"` lays the screen type over the finished, graded frame (its colours
exactly as written, no grain or vignette on it: type set on a photograph) instead of under the grade (\"graded\", the
default). `[post] keep = {cast, materials, saturation}` keeps those materials of a cast member in colour where they are
seen (her eyes in a black-and-white picture) through the mask mk render draws beside each frame (keep/<frame>.png): a
missing mask is an error unless --allow-gaps; inside a cut effect's window the frame is graded whole. [[post.span]]
entries grade a part of the clip their own way: from, to (clip seconds: the frames a [[shot]] with the same numbers
holds), fade (seconds its grade takes to come in and to go out: a number or [in, out], default 0) and any of the grade's
keys, laid over [post]'s (docs/design.md: Post).

[[transition]], [[insert]] and [[glitch]] entries (docs/design.md: Shots: Transitions and inserts, Glitches) are
composited from the layers mk render drew next to the frames, before the grade: the grade, grain and vignette cover the
whole frame. A missing layer is an error unless --allow-gaps (then the plain cut shows there); --no-transitions leaves the
effects out. [[fx]] frame effects (lens, echo, slitscan, push, scope; docs/design.md: Shots: Frame effects) follow, in
the order of the table, reading the rendered frames around each one. Lens streaks ([post] streaks) are drawn from the
result's brightest lights; then screen type ([[text]] with
`screen`, docs/design.md: Text) is laid over it: <frames>/screen/<frame>.png, drawn by mk render. A page turn at the
clip's end, the loop's wrap, comes after all that: each frame of its window as finished turns over frame 0 as finished
(its own effects and screen type on), held still, and the grade covers the result; screen type laid over the graded
picture and the keep masks turn with the page. With [look] breathe every colour all that takes from the palette (the
effects', the streaks', the grade's floor, split toning and halation) is each frame's mix of the two palettes' colours
(docs/design.md: Post).

[[excerpt]] entries (name, from, to in clip seconds, outputs, loop) are spans written as videos of their own beside each
output, <project>/out/<name>_<output>_<excerpt>[_<preset>].mp4: the frames of the span as the encoder takes them (nothing
is finished twice), with the clip's sound over them, faded out at the end unless `loop = true` (a loop for a feed runs
back into its start).

The frames are finished on the graphics card, one output after another, under the GPU lock (mk gpu). The encoder is
[post] encoder (or --encoder): \"vaapi\" (the default for every preset: the card's H.264 encoder through VAAPI on the
config's vaapi_device, constant QP --crf, by default 10 for the final preset, visually lossless (its file is uploaded and
encoded again anyway), and 18 for the others) or \"x264\", only when asked (libx264 at [post] x264_preset or
--x264-preset, CRF --crf, 15 by default; without a preset \"slow\" for the final preset and \"veryfast\" for the others).

Drawing and finishing at once, with no picture on the disk between: `mk render --post`.

Examples:
  mk post --preset draft
  mk post --preset final --to ~/share
  mk post --preset final --encoder x264
";

/// grade frames and encode MP4s with audio
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// which render folder under renders/ (draft, preview, final)
    #[arg(long, default_value = "draft")]
    preset: String,
    /// output(s) to encode (default: all)
    #[arg(long, value_name = "NAME")]
    output: Vec<String>,
    /// also copy the videos here
    #[arg(long, value_name = "DIR")]
    to: Option<PathBuf>,
    /// encode without the song
    #[arg(long)]
    no_audio: bool,
    /// repeat the previous frame for a missing frame and show the plain cut where an effect's layer is missing
    #[arg(long)]
    allow_gaps: bool,
    /// composite no [[transition]] / [[insert]] / [[glitch]] / [[fx]]: plain cuts
    #[arg(long)]
    no_transitions: bool,
    /// quality, lower is better: VAAPI's constant QP (default 10 for --preset final, 18 for the others) or x264's CRF
    /// (default 15)
    #[arg(long)]
    crf: Option<u32>,
    /// vaapi (default, or [post] encoder: the GPU's H.264) or x264 (the CPU's, only when asked)
    #[arg(long, value_parser = ["vaapi", "x264"])]
    encoder: Option<String>,
    /// x264's preset (default [post] x264_preset, else slow for --preset final and veryfast for the others)
    #[arg(long, value_parser = X264_PRESETS)]
    x264_preset: Option<String>,
    #[command(flatten)]
    project: ProjectArg,
}

impl Args {
    /// `mk render --post-args`: mk post's own flags, for the render's preset.
    pub fn beside(preset: &str, flags: &str) -> Result<Args> {
        let words = shell_words(flags).or_usage()?;
        let args: Args = crate::read("mk render --post-args", words.into_iter());
        if args.allow_gaps || !args.output.is_empty() || args.project.project.is_some() {
            return Err(usage("--post-args: --output, --project and --allow-gaps are mk render's to say, not mk post's"));
        }
        Ok(Args { preset: preset.to_owned(), ..args })
    }
}

/// The song under the clip.
pub struct Audio {
    file: PathBuf,
    start: f64,
    duration: f64,
    /// ffmpeg's filter of the whole clip's sound.
    sound: String,
}

/// What every output is finished with, checked before anything is drawn.
pub struct Settled<'a> {
    pub film: Film<'a>,
    pub audio: Option<Audio>,
    pub mastering: Option<Value>,
    vaapi: bool,
    x264: String,
    quality: u32,
    excerpts: Vec<Excerpt>,
    gaps: bool,
    device: String,
}

/// The clip's sound mastered by `[audio.master]` into the project's cache, and what that did to it.
fn mastered(proj: &Project, audio: &toml::Table, song: &Path, start: f64) -> Result<(PathBuf, Value)> {
    let hits = audio.get("hits").and_then(toml::Value::as_str).filter(|h| !h.is_empty());
    let hits = proj.path(hits.ok_or_else(|| usage("[audio.master] needs [audio] hits, the file whose lane names the booms"))?);
    if !hits.is_file() {
        return Err(usage(format_args!("[audio] hits {} not found", hits.display())));
    }
    let Value::Object(hits) = pyjson::read(&hits).or_usage()? else {
        return Err(usage(format_args!("[audio] hits {}: not a table of lanes", hits.display())));
    };
    let rate = master::SR.to_string();
    let raw = Command::new("ffmpeg")
        .args(["-v", "error", "-ss", &format!("{start:.6}"), "-t", &format!("{:.6}", proj.duration), "-i"])
        .arg(song)
        .args(["-ac", "2", "-ar", &rate, "-f", "f32le", "-"])
        .stdin(Stdio::null())
        .stderr(Stdio::inherit())
        .output()
        .context("cannot start ffmpeg")?;
    if !raw.status.success() {
        bail!("ffmpeg failed reading {}", song.display());
    }
    let sample = |b: &[u8]| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let side = |at: usize| raw.stdout.chunks_exact(8).map(|b| sample(&b[at..])).collect::<Vec<f64>>();
    let settings = audio.get("master").context("[audio] master")?;
    let (y, report) = master::master(&[side(0), side(4)], master::SR, &hits, settings).or_usage()?;
    let folder = proj.mk_dir()?.join("cache/post");
    make_dir(&folder)?;
    let out = folder.join("master.wav");
    let bytes: Vec<u8> = y[0].iter().zip(&y[1]).flat_map(|(l, r)| [*l as f32, *r as f32]).flat_map(f32::to_le_bytes).collect();
    let mut ffmpeg = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "f32le", "-ar", &rate, "-ac", "2", "-i", "-", "-c:a", "pcm_f32le"])
        .arg(&out)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .context("cannot start ffmpeg")?;
    let wrote = std::io::Write::write_all(&mut ffmpeg.stdin.take().context("ffmpeg's stdin")?, &bytes);
    if !ffmpeg.wait()?.success() || wrote.is_err() {
        bail!("ffmpeg failed writing {}", out.display());
    }
    Ok((out, serde_json::to_value(report)?))
}

/// The settings of a run; `effects` false: without the cut's and the frame effects.
pub fn settle<'a>(args: &Args, proj: &'a Project, effects: bool) -> Result<Settled<'a>> {
    film::retired(proj);
    let none = toml::Table::new();
    let table = |k: &str| proj.data.get(k).and_then(toml::Value::as_table).unwrap_or(&none);
    let (post, audio) = (table("post"), table("audio"));
    let word = |given: &Option<String>, key: &str, among: &[&str], other: &str| -> Result<String> {
        let own = || post.get(key).filter(|v| mk_base::table::truthy(v));
        match (given, own()) {
            (Some(g), _) => Ok(g.clone()),
            (None, None) => Ok(other.to_owned()),
            (None, Some(v)) => match v.as_str().filter(|s| among.contains(s)) {
                Some(s) => Ok(s.to_owned()),
                None => Err(usage(format_args!("[post] {key} = {}: one of {}", v.repr(), among.join(", ")))),
            },
        }
    };
    let last = args.preset == "final";
    let vaapi = word(&args.encoder, "encoder", &["vaapi", "x264"], "vaapi")? == "vaapi";
    let x264 = word(&args.x264_preset, "x264_preset", &X264_PRESETS, if last { "slow" } else { "veryfast" })?;
    let device = config::load()?.vaapi_device;
    let still = proj.last_frame() == proj.frame0;
    if vaapi && !still && !Path::new(&device).exists() {
        return Err(usage(format_args!("encoder vaapi: no device {device} (the config's vaapi_device, MK_VAAPI_DEVICE); \
                                       --encoder x264 encodes on the CPU")));
    }
    let quality = args.crf.unwrap_or(match (vaapi, last) {
        (true, true) => QP_FINAL,
        (true, false) => QP_DRAFT,
        _ => CRF,
    });
    let names: Vec<String> = proj.outputs.iter().map(|o| o.name.clone()).collect();
    let excerpts = if still { Vec::new() } else { excerpts(&proj.data, proj.duration, proj.fps, &names).or_usage()? };
    let film = Film::new(proj, effects && !args.no_transitions, film::breath(proj).or_usage()?).or_usage()?;
    let (mut song, mut mastering) = (None, None);
    if let Some(f) = audio.get("file").and_then(toml::Value::as_str).filter(|f| !f.is_empty() && !args.no_audio && !still) {
        let mut file = proj.path(f);
        if !file.exists() {
            return Err(usage(format_args!("[audio] file {} not found", file.display())));
        }
        let mut start = mk_tools::common::number(audio.get("start")).unwrap_or(0.0);
        let sound = clip_sound(proj.duration, audio).or_usage()?;
        if audio.contains_key("master") {
            let (wav, said) = mastered(proj, audio, &file, start)?;
            (file, start, mastering) = (wav, 0.0, Some(said));
        }
        song = Some(Audio { file, start, duration: proj.duration, sound });
    }
    Ok(Settled { film, audio: song, mastering, vaapi, x264, quality, excerpts, gaps: args.allow_gaps, device })
}

/// Where an output's video of a preset goes (or its still, or an excerpt of it).
fn video_of(proj: &Project, output: &str, preset: &str, still: bool, excerpt: Option<&str>) -> PathBuf {
    let part = excerpt.map(|e| format!("_{e}")).unwrap_or_default();
    let suffix = if preset == "final" { String::new() } else { format!("_{preset}") };
    proj.root.join("out").join(format!("{}_{output}{part}{suffix}.{}", proj.name, if still { "png" } else { "mp4" }))
}

/// ffmpeg's arguments for an output, in the parts that a video some of which stays is put together by.
struct Encoding {
    /// Up to the frames on its stdin.
    head: Vec<String>,
    song: Vec<String>,
    sound: Vec<String>,
    /// The picture and its codec.
    picture: Vec<String>,
    tail: Vec<String>,
    /// The excerpts' own.
    more: Vec<String>,
    /// Columns and rows past the picture, its edge repeated over them, that whole macroblocks need.
    pad: [usize; 2],
}

fn words<const N: usize>(w: [&str; N]) -> Vec<String> {
    w.map(str::to_owned).into()
}

/// The card's H.264 encoder at a constant quality. Without B-frames: with them it leaves torn blocks in some frames.
fn card(quality: &str) -> Vec<String> {
    words(["-c:v", "h264_vaapi", "-rc_mode", "CQP", "-qp", quality, "-bf", "0", "-async_depth", "8"])
}

impl Encoding {
    /// To read `frames` frames of `size` on its stdin and write `{out}`: H.264 by the card at a constant quality, or by
    /// libx264. The frames come as NV12, BT.709 of limited range already.
    fn of(s: &Settled, [w, h]: [u32; 2], fps: f64, frames: usize, parts: &[(&Excerpt, PathBuf)]) -> Encoding {
        let pad = if s.vaapi { [w, h].map(|v| (v.next_multiple_of(16) - v) as usize) } else { [0, 0] };
        let mut head = words(["ffmpeg", "-y", "-loglevel", "error"]);
        if s.vaapi {
            head.extend(words(["-vaapi_device", &s.device]));
        }
        let given = format!("{}x{}", w as usize + pad[0], h as usize + pad[1]);
        head.extend(words(["-f", "rawvideo", "-pix_fmt", "nv12", "-s", &given, "-r", &fps.to_string(), "-i", "-"]));
        let song = s.audio.as_ref().map_or_else(Vec::new, |a| {
            words(["-ss", &format!("{:.6}", a.start), "-t", &format!("{:.6}", a.duration), "-i", &a.file.to_string_lossy()])
        });
        let sound = |filter: &str| match &s.audio {
            Some(_) => words(["-map", "0:v", "-map", "1:a", "-af", &format!("{filter},{RATES}"), "-c:a", "aac", "-b:a", "320k"]),
            None => Vec::new(),
        };
        let picture = |cut: Option<&str>| {
            let mut chain: Vec<&str> = cut.into_iter().chain([TAGS]).collect();
            if s.vaapi {
                chain.push("hwupload");
            }
            let mut out = words(["-vf", &chain.join(",")]);
            let q = s.quality.to_string();
            if s.vaapi {
                out.extend(card(&q));
                if pad != [0, 0] {
                    let crop = format!("h264_metadata=crop_right={}:crop_bottom={}", pad[0], pad[1]);
                    out.extend(words(["-bsf:v", &crop]));
                }
            } else {
                out.extend(words(["-c:v", "libx264", "-preset", &s.x264, "-crf", &q, "-pix_fmt", "yuv420p", "-tune", "film"]));
            }
            out
        };
        // the file's index is laid down first, in room kept for it
        let room = (65536.0 + 128.0 * np::rint(frames as f64 * (1.0 + 100.0 / fps))).to_string();
        let tail = |out: &str| words(["-moov_size", &room, out]);
        let mut more = Vec::new();
        for (e, out) in parts {
            let (cut, faded) = e.filters(fps);
            more.extend(sound(&faded));
            more.extend(picture(Some(&cut)));
            more.extend(tail(&out.to_string_lossy()));
        }
        let whole = s.audio.as_ref().map_or_else(Vec::new, |a| sound(&a.sound));
        Encoding { head, song, sound: whole, picture: picture(None), tail: tail("{out}"), more, pad }
    }

    fn whole(&self) -> Vec<String> {
        [&self.head, &self.song, &self.sound, &self.picture, &self.tail, &self.more].into_iter().flatten().cloned().collect()
    }

    /// Frames on stdin into a video of them alone, without sound: a part of the clip (stays::Stream reads it).
    fn segment(&self) -> Vec<String> {
        let (map, stream) = (words(["-map", "0:v"]), words(["-g", "120", "-f", "mp4", "{out}"]));
        [&self.head, &map, &self.picture, &stream].into_iter().flatten().cloned().collect()
    }

    /// The parts as one such video on stdin (stays::Stream::write) and the song into the video.
    fn join(&self) -> Vec<String> {
        let head = words(["ffmpeg", "-y", "-loglevel", "error", "-f", "mp4", "-i", "-"]);
        [&head, &self.song, &self.sound, &words(["-c:v", "copy"]), &self.tail].into_iter().flatten().cloned().collect()
    }
}

/// The files a render makes, by their path in the output's folder.
pub struct Coming(pub Vec<String>);

impl Coming {
    pub fn of(plan: &RenderPlan) -> Coming {
        let mut out: Vec<String> = plan.frames.iter().map(|f| format!("{f:05}.png")).collect();
        for (f, items) in &plan.request.items {
            out.extend(items.iter().filter_map(|i| i.rel(*f)));
        }
        out.extend(plan.request.keep.iter().flat_map(|k| &k.frames).map(|f| format!("keep/{f:05}.png")));
        out.extend(plan.request.screen.iter().map(|f| format!("screen/{f:05}.png")));
        out.extend(plan.negative.iter().map(|f| format!("negative/{f:05}.png")));
        Coming(out)
    }
}

/// A render that hands its pictures on in memory.
pub struct Drawn {
    pub job: Draw,
    /// What each frame and its layers are drawn from.
    pub keys: HashMap<String, String>,
    /// Where what the video there was made from is written down.
    pub state: PathBuf,
    pub coming: Coming,
}

/// Frames planned ahead of those being finished: what they hand to mkr-post lies in memory.
const AHEAD: usize = 240;
const PLANNERS: usize = 8;

/// One output finished and encoded; its report.
#[allow(clippy::too_many_arguments)]
pub fn finish(
    proj: &Project,
    s: &Settled,
    around: &Around,
    output: &str,
    preset: &str,
    size: [u32; 2],
    dir: &Path,
    drawn: Option<Drawn>,
    scratch: &Scratch,
) -> Result<Value> {
    let t0 = Instant::now();
    let all: Vec<i64> = (proj.frame0..=proj.last_frame()).collect();
    let still = all.len() == 1;
    let frames: BTreeSet<i64> = match &drawn {
        Some(_) => all.iter().copied().collect(),
        None => all.iter().copied().filter(|f| dir.join(format!("{f:05}.png")).metadata().is_ok_and(|m| m.len() > 0)).collect(),
    };
    let missing: Vec<i64> = all.iter().copied().filter(|f| !frames.contains(f)).collect();
    if frames.is_empty() {
        return Err(usage(format_args!("{output}: no frames in {}", dir.display())));
    }
    if !missing.is_empty() && !s.gaps {
        let first: Vec<_> = missing.iter().take(5).map(i64::to_string).collect();
        return Err(usage(format_args!("{output}: {} frames missing in {} (first {}); render them or pass --allow-gaps",
                                      missing.len(), dir.display(), first.join(", "))));
    }
    if drawn.is_none() && s.film.keep.is_some() && !s.gaps {
        let bare: Vec<i64> = frames.iter().copied().filter(|f| !dir.join(format!("keep/{f:05}.png")).is_file()).collect();
        if let Some(f) = bare.first() {
            return Err(usage(format_args!("{output}: {} keep masks missing in {}/keep (first {f}): mk render draws them for \
                                           [post] keep; or pass --allow-gaps", bare.len(), dir.display())));
        }
    }
    let stopped = Arc::new(AtomicBool::new(false));
    let coming = drawn.as_ref().map(|d| finish::Coming {
        files: d.coming.0.iter().map(|rel| dir.join(rel)).collect::<HashSet<_>>(),
        stopped: stopped.clone(),
    });
    let draw = coming.as_ref().map(|c| c.files.clone());
    let bare_cut = mk_film::cut::CutPlan::of(&toml::Table::new(), proj.fps, proj.frame0, &mk_base::palette::of(&proj.data)?)?;
    let folder = Folder::new(Of {
        proj,
        cut: s.film.cut.as_ref().unwrap_or(&bare_cut),
        output,
        size,
        dir: dir.to_owned(),
        frames,
        coming,
        outside: around,
        scratch: scratch.0.clone(),
        room: film::room(),
    })
    .or_usage()?;
    let ask = Ask { gaps: s.gaps };
    make_dir(&proj.root.join("out"))?;
    let out = video_of(proj, output, preset, still, None);
    let mut setup = s.film.setup(size, &scratch.0)?;
    let mut said = json!({if still { "image" } else { "video" }: out, "frames": all.len(), "missing": missing.len(), "size": size});
    let counts = if still {
        let (job, counts) = s.film.with(&folder, |p| p.job(all[0], ask)).or_usage()?;
        let gpu = mkr_post::gpu::Gpu::new()?;
        finish::draw(gpu, setup, [Ok(job)], |_, darkest, rgb| {
            said["min_luma"] = round(f64::from(darkest), 4).into();
            whole(&out, |to| Ok(image::save_buffer(to, rgb, size[0], size[1], image::ColorType::Rgb8)?))
        })?;
        counts
    } else {
        let parts: Vec<(&Excerpt, PathBuf)> = s.excerpts.iter().filter(|e| e.outputs.iter().any(|o| o == output))
            .map(|e| (e, video_of(proj, output, preset, false, Some(&e.name)))).collect();
        if size[0] % 4 != 0 {
            return Err(usage(format_args!("{output}: {} x {} pixels: a video is a multiple of 4 wide", size[0], size[1])));
        }
        // written beside those there, which stay until the new ones are whole
        let unfinished: Vec<(&Excerpt, PathBuf)> = parts.iter().map(|(e, p)| (*e, beside(p))).collect();
        let ffmpeg = Encoding::of(s, size, proj.fps, all.len(), &unfinished);
        setup.yuv = true;
        let files = if drawn.is_some() { s.film.with(&folder, |p| p.looks_into()).or_usage()? } else { Vec::new() };
        let (render, keep) = match drawn {
            None => (None, None),
            Some(d) => {
                // what an effect makes of a picture planning looked into is not known before it is drawn
                let keep = (s.vaapi && parts.is_empty() && files.is_empty()).then(|| stays::Keep {
                    state: d.state,
                    scratch: scratch.0.clone(),
                    keys: d.keys,
                    segment: ffmpeg.segment(),
                    join: ffmpeg.join(),
                });
                (Some(d.job), keep)
            }
        };
        let post = PostJob {
            setup,
            frame0: proj.frame0,
            first: 0,
            reach: None,
            until: Default::default(),
            encoder: Some(ffmpeg.whole()),
            yuv: true,
            pad: ffmpeg.pad,
            files,
            draw,
            keep,
        };
        let done = planned(s, &folder, &all, ask, &stopped, |feed| make(render, post, feed, &out.to_string_lossy(), &stopped));
        for ((_, from), (_, to)) in unfinished.iter().zip(&parts) {
            match &done {
                Ok(_) => std::fs::rename(from, to).with_context(|| to.display().to_string())?,
                // not there is as good as gone
                Err(_) => _ = std::fs::remove_file(from),
            }
        }
        let (made, counts) = done?;
        for (to, from) in [("min_luma", "min_luma"), ("kept", "kept"), ("waits", "waits"), ("render", "render")] {
            if let Some(v) = made.get(from).filter(|v| !v.is_null()) {
                said[to] = v.clone();
            }
        }
        if let Some(v) = said["min_luma"].as_f64() {
            said["min_luma"] = round(v, 4).into();
        }
        said["encoder"] = match s.vaapi {
            true => format!("vaapi qp {}", s.quality),
            false => format!("x264 {} crf {}", s.x264, s.quality),
        }
        .into();
        if !parts.is_empty() {
            let of = |(e, out): &(&Excerpt, PathBuf)| {
                (e.name.clone(), json!({"video": out, "frames": e.frames, "seconds": round(e.frames as f64 / proj.fps, 4)}))
            };
            said["excerpts"] = Value::Object(parts.iter().map(of).collect());
        }
        counts
    };
    said["screen_type_frames"] = counts.typed.into();
    if s.film.keep.is_some() {
        said["keep_frames"] = counts.kept.into();
    }
    if let Some(cut) = s.film.cut.as_ref().filter(|c| c.has_effects()) {
        said["effects"] = json!({"transitions": cut.transitions.len(), "inserts": cut.inserts.len(),
                                 "glitches": cut.glitches.len(), "fx": cut.fx.len(), "frames_without_layers": counts.bare});
    }
    said["seconds"] = round(t0.elapsed().as_secs_f64(), 1).into();
    Ok(said)
}

/// `make` fed with the frames' jobs, planned beside it on threads of their own: what it made, and what the jobs say.
fn planned<R>(s: &Settled, folder: &Folder, frames: &[i64], ask: Ask, stopped: &AtomicBool, make: impl FnOnce(Feed) -> Result<R>) -> Result<(R, Counts)> {
    // threads of its own: they may wait for a picture the renderer draws with the program's others
    let pool = rayon::ThreadPoolBuilder::new().num_threads(PLANNERS).thread_name(|i| format!("plan-{i}")).build()?;
    let (tx, rx) = mpsc::sync_channel(AHEAD);
    std::thread::scope(|scope| {
        let planner = scope.spawn(|| {
            let tx = tx;
            let all = caught("planning the frames", || s.film.with(folder, |p| {
                let mut sum = Counts::default();
                for some in frames.chunks(4 * PLANNERS) {
                    let jobs: Vec<_> = pool.install(|| some.par_iter().map(|f| p.job(*f, ask)).collect());
                    for job in jobs {
                        let (job, c) = job?;
                        sum = Counts { typed: sum.typed + c.typed, kept: sum.kept + c.kept, bare: sum.bare + c.bare };
                        if tx.send(Ok(job)).is_err() {
                            return Ok(sum);             // the film stopped, and says why itself
                        }
                    }
                }
                Ok(sum)
            }));
            // nobody there to be told: the same
            all.map_err(|e| tx.send(Err(e)).ok()).unwrap_or_default()
        });
        let made = caught("the film", || make(Feed::of(rx.into_iter())));
        stopped.store(true, Ordering::Release);
        let counts = planner.join().map_err(|_| anyhow::anyhow!("planning the frames stopped"))?;
        Ok((made?, counts))
    })
}

/// A finished file made by `make` beside the one there and put in its place when it is whole.
fn whole(file: &Path, make: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let half = beside(file);
    let made = make(&half).and_then(|()| Ok(std::fs::rename(&half, file)?));
    if made.is_err() {
        // not there is as good as gone
        std::fs::remove_file(&half).ok();
    }
    made.with_context(|| file.display().to_string())
}

/// `--to`: the videos copied there as well.
pub fn copies(args: &Args, report: &mut Map<String, Value>) -> Result<()> {
    let Some(to) = args.to.as_ref().map(config::expand) else { return Ok(()) };
    for said in report.values_mut() {
        let excerpts = said["excerpts"].as_object().into_iter().flatten().map(|(_, e)| &e["video"]);
        let mut copied = None;
        for from in [&said["video"], &said["image"]].into_iter().chain(excerpts).filter_map(Value::as_str).map(Path::new) {
            let dest = to.join(from.file_name().unwrap_or_default());
            whole(&dest, |half| Ok(std::fs::copy(from, half).map(drop)?)).with_context(|| format!("cannot copy {}", from.display()))?;
            copied.get_or_insert(dest);
        }
        said["copied"] = json!(copied);
    }
    Ok(())
}

pub fn run(args: Args) -> Result<()> {
    let proj = args.project.need()?;
    let outs = film::outputs(&proj, &args.output)?;
    let t0 = Instant::now();
    let around = Around::default();
    let s = settle(&args, &proj, true)?;
    let mut report = Map::new();
    let mut held = false;
    for out in outs {
        let dir = crate::render::folder(&proj, &args.preset, &out.name);
        let scratch = Scratch::new("mkpost")?;
        // the size of what was rendered, even as H.264 takes it
        let first = std::fs::read_dir(&dir).into_iter().flatten().flatten().map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "png")).min();
        let first = first.ok_or_else(|| usage(format_args!("{}: no frames in {}", out.name, dir.display())))?;
        let (w, h) = image::image_dimensions(&first).with_context(|| first.display().to_string())?;
        if !held {
            mkr_gpulock::hold()?;
            held = true;
        }
        let one = finish(&proj, &s, &around, &out.name, &args.preset, [w / 2 * 2, h / 2 * 2], &dir, None, &scratch)?;
        report.insert(out.name.clone(), one);
    }
    copies(&args, &mut report)?;
    emit(&json!({"preset": args.preset, "seconds": round(t0.elapsed().as_secs_f64(), 1), "audio": s.audio.is_some(),
                 "audio_master": s.mastering, "outputs": report}))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A moving, grainy picture coded by the card is the picture in every frame (skipped without a card that encodes).
    #[test]
    fn no_frame_from_the_card_is_torn() {
        const FRAME: usize = 544 * 960 * 3 / 2;
        let at = std::env::temp_dir().join(format!("mk-torn-{}.mp4", std::process::id()));
        let file = at.to_string_lossy().into_owned();
        let ffmpeg = |args: Vec<String>| {
            Command::new("ffmpeg").args(["-v", "error", "-y"]).args(args).stdin(Stdio::null()).output().expect("ffmpeg")
        };
        let source = words(["-f", "lavfi", "-i", "mandelbrot=s=544x960:r=60:start_scale=0.4,noise=all_seed=7:alls=10:allf=t"]);
        let raw = words(["-frames:v", "60", "-pix_fmt", "nv12", "-f", "rawvideo", "-"]);
        let device = config::load().expect("the settings").vaapi_device;
        let coded = ffmpeg([words(["-vaapi_device", &device]), source.clone(), words(["-frames:v", "60", "-vf", "format=nv12,hwupload"]),
                            card("10"), vec![file.clone()]].concat());
        if !coded.status.success() {
            eprintln!("no card that encodes, skipped: {}", String::from_utf8_lossy(&coded.stderr));
            return;
        }
        let (given, seen) = (ffmpeg([source, raw.clone()].concat()).stdout, ffmpeg([words(["-i", &file]), raw].concat()).stdout);
        std::fs::remove_file(&at).expect("the coded clip");
        assert_eq!((given.len(), seen.len()), (60 * FRAME, 60 * FRAME));
        let torn: Vec<(usize, u8)> = given.chunks(FRAME).zip(seen.chunks(FRAME)).map(|(a, b)| a.iter().zip(b).map(|(a, b)| a.abs_diff(*b)).max().unwrap())
            .enumerate().filter(|(_, d)| *d > 40).collect();
        assert!(torn.is_empty(), "frames and the levels they are off by: {torn:?}");
    }

    /// A video whose second half is made anew: the parts read, joined and decoded again are the frames they were.
    #[test]
    fn parts_join_into_the_frames_they_hold() {
        use std::io::Write;
        const N: usize = 240;
        let at = std::env::temp_dir().join(format!("mk-join-{}", std::process::id()));
        std::fs::create_dir_all(&at).expect("a folder");
        let e = Encoding {
            head: words(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x64", "-r", "30", "-i", "-"]),
            song: Vec::new(),
            sound: Vec::new(),
            picture: words(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]),
            tail: words(["{out}"]),
            more: Vec::new(),
            pad: [0, 0],
        };
        let run = |argv: Vec<String>, out: &Path, give: &dyn Fn(&mut dyn Write)| {
            let argv: Vec<String> = argv.iter().map(|a| a.replace("{out}", &out.to_string_lossy())).collect();
            let mut ffmpeg = Command::new(&argv[0]).args(&argv[1..]).stdin(Stdio::piped()).spawn().expect("ffmpeg");
            give(&mut ffmpeg.stdin.take().expect("its stdin"));
            assert!(ffmpeg.wait().expect("ffmpeg").success(), "{argv:?}");
        };
        let grey = |from: usize, n: usize| move |to: &mut dyn Write| (from..from + n).for_each(|i| to.write_all(&[i as u8; 64 * 64]).expect("a frame"));
        let frames = |file: &Path| Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(file).args(["-f", "framemd5", "-"]).output().expect("ffmpeg").stdout
            .split(|b| *b == b'\n').filter(|l| !l.starts_with(b"#") && !l.is_empty()).map(|l| l.rsplit(|b| *b == b',').next().unwrap().to_vec()).collect::<Vec<_>>();
        let [whole, part, joined] = ["whole", "part", "joined"].map(|n| at.join(format!("{n}.mp4")));
        run(e.segment(), &whole, &grey(0, N));
        run(e.segment(), &part, &grey(7, N / 2));
        let [a, b] = [&whole, &part].map(|p| stays::Stream::open(p).expect("a part"));
        let from: Vec<_> = (0..N / 2).map(|k| (&a, k)).chain((0..N / 2).map(|k| (&b, k))).collect();
        run(e.join(), &joined, &|mut to| a.write(&from, &mut to).expect("the join"));
        assert_eq!(frames(&joined), [&frames(&whole)[..N / 2], &frames(&part)].concat());
        std::fs::remove_dir_all(&at).ok();
    }
}
