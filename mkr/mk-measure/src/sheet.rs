//! Stills cut from a video for someone to step through: on sheets, each under its frame's number, or each in a file of its own.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::Result;
use mk_base::text::draw::Type;
use serde_json::{Value, json};

use crate::picture::{Picture, YELLOW, is_picture, write};
use crate::video::Video;
use crate::{Answer, frames, text, usage};

/// Pixels beside a still and above it, for its number.
const GAP: usize = 4;
const HEAD: usize = 16;
/// The widest and highest a JPEG can be.
const LARGEST: usize = 65535;

const HELP: &str = "\
Frames of a video on a sheet, each under its number, or each in a file of its own.

Which frames, one of:
  --frames SPEC    181:280 (its end too), 181:280:5, 100,140,200
  --every SECONDS  one a beat, from --from on
  --around CUTS    each cut's first frame: 10 frames before it, the last before it, itself, 10 after it (past the end the
                   film goes on at its start, so 0 is a loop's join)
Where they go:
  --out sheet.jpg  a sheet (.png too); with --rows as many as it takes: sheet_1.jpg, sheet_2.jpg, ...
  --out FOLDER     each frame in a file, at full size when no --width is given

Examples:
  mk video stills out/film.mp4 --frames 1170:1180,3052 --out step.jpg
  mk video stills out/film.mp4 --every 0.5 --rows 4 --columns 12 --out beats.jpg
  mk video stills out/film.mp4 --around 0,480,912 --out cuts.jpg
  mk video stills out/film.mp4 --frames 600:640 --crop 300,900,700,1300 --width 400 --out hand.jpg   # a hand, step by step
  mk video stills out/film.mp4 --frames 31,95,158 --out shots/
";

/// frames on a sheet, or each in a file
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
#[command(group = clap::ArgGroup::new("which").required(true))]
pub struct Args {
    /// the encoded video
    pub video: PathBuf,
    /// a frame spec
    #[arg(long, value_name = "SPEC", group = "which")]
    pub frames: Option<String>,
    /// one frame every so many seconds
    #[arg(long, value_name = "SECONDS", group = "which")]
    pub every: Option<f64>,
    /// the first one's second, for --every
    #[arg(long, value_name = "SECONDS", default_value_t = 0.0, requires = "every")]
    pub from: f64,
    /// the frames on both sides of these cuts
    #[arg(long, value_name = "CUTS", group = "which")]
    pub around: Option<String>,
    /// a picture's name for a sheet, a folder's for single pictures
    #[arg(long, value_name = "OUT")]
    pub out: PathBuf,
    /// a still's width in pixels (a sheet's: 270 if not given)
    #[arg(long, value_name = "PIXELS")]
    pub width: Option<usize>,
    /// stills in a row
    #[arg(long, value_name = "N", default_value_t = 8)]
    pub columns: usize,
    /// rows on a sheet (default: all on one)
    #[arg(long, value_name = "N")]
    pub rows: Option<usize>,
    /// only this part of the picture, in the video's own pixels (left, top, right, bottom)
    #[arg(long, value_name = "X0,Y0,X1,Y1")]
    pub crop: Option<String>,
}

/// The left, top, width and height of an `X0,Y0,X1,Y1` inside the picture.
fn part(said: &str, [w, h]: [usize; 2]) -> Result<[usize; 4]> {
    let v: Option<Vec<usize>> = said.split(',').map(|v| v.trim().parse().ok()).collect();
    match v.as_deref() {
        Some(&[x0, y0, x1, y1]) if x0 < x1 && y0 < y1 && x1 <= w && y1 <= h => Ok([x0, y0, x1 - x0, y1 - y0]),
        _ => Err(usage(format_args!("--crop {said}: want X0,Y0,X1,Y1 in pixels, inside the video's {w} x {h}"))),
    }
}

/// The frames asked for, in the order they are laid down.
fn wanted(args: &Args, video: &Video) -> Result<Vec<usize>> {
    if let Some(spec) = &args.frames {
        return frames(spec);
    }
    let n = video.count()?;
    if let Some(cuts) = &args.around {
        let cuts = frames(cuts)?;
        if let Some(c) = cuts.iter().find(|c| **c >= n) {
            return Err(usage(format_args!("--around {c}: {} has the frames 0 to {}", args.video.display(), n.saturating_sub(1))));
        }
        return Ok(cuts.iter().flat_map(|c| [-10, -1, 0, 10].map(|d| (*c as i64 + d).rem_euclid(n as i64) as usize)).collect());
    }
    let every = args.every.unwrap_or_default();
    if every * video.fps < 1.0 || args.from < 0.0 {
        return Err(usage(format_args!("--every {every}: want a frame ({:.4} s) or more, --from 0 or more", 1.0 / video.fps)));
    }
    let at = |k: usize| ((args.from + k as f64 * every) * video.fps).round() as usize;
    let all: Vec<usize> = (0..).map(at).take_while(|f| *f < n).collect();
    if all.is_empty() { Err(usage(format_args!("--from {}: the video ends before it", args.from))) } else { Ok(all) }
}

/// A sheet on its way: `left` stills are still to come.
struct Sheet {
    picture: Option<Picture>,
    left: usize,
}

/// `out` itself, or `out_2.jpg` for the second of several.
fn named(out: &Path, k: usize, of: usize) -> PathBuf {
    if of == 1 {
        return out.into();
    }
    let part = |v: Option<&std::ffi::OsStr>| v.unwrap_or_default().to_string_lossy().into_owned();
    out.with_file_name(format!("{}_{}.{}", part(out.file_stem()), k + 1, part(out.extension())))
}

fn sheets(args: &Args, video: &Video, wanted: &[usize], cut: Option<[usize; 4]>, [w, h]: [usize; 2]) -> Result<Value> {
    let columns = args.columns;
    let each = columns * args.rows.unwrap_or(wanted.len().div_ceil(columns));
    let size = |n: usize| [columns * (w + GAP), n.div_ceil(columns) * (h + HEAD)];
    let [sw, sh] = size(each.min(wanted.len()));
    if sw.max(sh) > LARGEST {
        return Err(usage(format_args!("a sheet of {sw} x {sh} pixels is larger than a picture file can be: fewer --rows or --columns")));
    }
    let parts: Vec<&[usize]> = wanted.chunks(each).collect();
    let all: Vec<_> = parts.iter().map(|p| Mutex::new(Sheet { picture: None, left: p.len() })).collect();
    let kind = Type::plain(10.0);
    video.frames(wanted, cut, [w, h], |f, px| {
        for (k, part) in parts.iter().enumerate() {
            let places: Vec<usize> = (0..part.len()).filter(|i| part[*i] == f).collect();
            if places.is_empty() {
                continue;
            }
            let mut sheet = all[k].lock().unwrap_or_else(|e| e.into_inner());
            let [sw, sh] = size(part.len());
            let picture = sheet.picture.get_or_insert_with(|| Picture::new(sw, sh));
            for i in &places {
                let [x, y] = [i % columns * (w + GAP), i / columns * (h + HEAD)];
                picture.paste(px, w, [x, y + HEAD - 2]);
                picture.label([x + 4, y + 1], &format!("f{f}"), &kind, YELLOW);
            }
            sheet.left -= places.len();
            // written as soon as it is full, so that few are held
            if sheet.left == 0
                && let Some(done) = sheet.picture.take()
            {
                done.write(&named(&args.out, k, parts.len()))?;
            }
        }
        Ok(())
    })?;
    let one = |(k, p): (usize, &&[usize])| json!({"out": text(&named(&args.out, k, parts.len())), "size": size(p.len()), "from": p[0], "to": p[p.len() - 1]});
    Ok(parts.iter().enumerate().map(one).collect())
}

pub fn run(args: Args) -> Result<Answer> {
    let video = Video::open(&args.video)?;
    let cut = args.crop.as_deref().map(|c| part(c, video.size)).transpose()?;
    if args.columns == 0 || args.rows == Some(0) || args.width.is_some_and(|w| w < 2) {
        return Err(usage("--columns and --rows are 1 or more, --width 2 or more"));
    }
    let wanted = wanted(&args, &video)?;
    let [cw, ch] = cut.map_or(video.size, |c| [c[2], c[3]]);
    let sheet = is_picture(&args.out);
    let size = match args.width.or(sheet.then_some(270)) {
        Some(w) => [w, (w * ch / cw / 2 * 2).max(2)],
        None => [cw, ch],
    };
    let mut report = json!({"video": text(&args.video), "stills": wanted.len(), "still": size});
    if sheet {
        report["sheets"] = sheets(&args, &video, &wanted, cut, size)?;
    } else {
        let name = |f: usize| format!("frame_{f:05}.png");
        std::fs::create_dir_all(&args.out)?;
        video.frames(&wanted, cut, size, |f, px| write(px, size, &args.out.join(name(f))))?;
        report["folder"] = text(&args.out).into();
        report["pictures"] = wanted.iter().map(|f| name(*f)).collect();
    }
    Ok(Answer { report, ok: true })
}
