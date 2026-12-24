//! Two videos compared frame by frame, small and softened, so that an encoder's grain does not count: the stretches where a
//! part of the picture is another one. It finds what a change to one shot did to the others.

use std::path::PathBuf;

use anyhow::{Result, ensure};
use rayon::prelude::*;
use serde_json::json;

use crate::video::Video;
use crate::{Answer, text, usage};

/// Pixels of the compared pictures' short side, and of the square each pixel is averaged over.
const SHORT: usize = 270;
const SOFT: usize = 5;
/// A pixel is off when a channel differs by more than a tenth: this much in sums over the square, of 255 a pixel.
const OFF: u16 = (SOFT * SOFT * 255 / 10) as u16;
/// A frame differs when more than this share of its pixels is off; frames nearer than `NEAR` are one stretch.
const SHARE: f64 = 0.004;
const NEAR: usize = 8;

const HELP: &str = "\
The frames in which two videos differ: more than 0.4 % of the picture off by more than a tenth, seen at 270 pixels across
and softened over 5 x 5, so that an encoder's grain does not count. For each stretch its worst frame and the share of the
picture off there; `mean` is the mean difference of all frames (1 = black against white).

Example:
  mk video compare new.mp4 old.mp4
  mk video compare shot.mp4 film.mp4 --first 480       # shot.mp4 begins at the film's frame 480
";

/// the frames in which two videos differ
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    pub a: PathBuf,
    pub b: PathBuf,
    /// the frame of B that A begins with; frames are told as B's
    #[arg(long, value_name = "FRAME", default_value_t = 0)]
    pub first: usize,
    /// decode on the graphics card (waits for the GPU lock)
    #[arg(long)]
    pub card: bool,
}

/// A row (or a column) `i` past the end is the one as far inside.
fn inside(i: isize, n: usize) -> usize {
    if i < 0 { (-i - 1) as usize } else if i as usize >= n { 2 * n - 1 - i as usize } else { i as usize }
}

/// The share of the pixels that are off and the mean difference, both of the channel that differs most.
fn differ(a: &[u8], b: &[u8], w: usize) -> (f64, f64) {
    let (h, reach) = (a.len() / (w * 3), (SOFT / 2) as isize);
    // a minus b, summed over the square: across first, then down
    let across: Vec<i16> = (0..h)
        .into_par_iter()
        .flat_map_iter(|y| {
            let [a, b] = [a, b].map(|p| &p[y * w * 3..][..w * 3]);
            (0..w * 3).map(move |i| {
                let (x, c) = ((i / 3) as isize, i % 3);
                (x - reach..=x + reach).map(|x| inside(x, w) * 3 + c).map(|k| a[k] as i16 - b[k] as i16).sum()
            })
        })
        .collect();
    let row = |y: isize| &across[inside(y, h) * w * 3..][..w * 3];
    let down = |y: usize| {
        let mut sums = vec![0i16; w * 3];
        for from in (y as isize - reach..=y as isize + reach).map(row) {
            sums.iter_mut().zip(from).for_each(|(s, v)| *s += v);
        }
        let most = sums.as_chunks::<3>().0.iter().map(|p| p.map(i16::unsigned_abs).into_iter().max().unwrap_or(0));
        most.fold((0usize, 0u64), |(off, all), v| (off + (v > OFF) as usize, all + v as u64))
    };
    let (off, all) = (0..h).into_par_iter().map(down).reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    let n = (w * h) as f64;
    (off as f64 / n, all as f64 / n / (SOFT * SOFT * 255) as f64)
}

/// Frames that differ, one after the other.
struct Stretch {
    from: usize,
    to: usize,
    worst: (usize, f64),
}

pub fn run(args: Args) -> Result<Answer> {
    let (mut a, mut b) = (Video::open(&args.a)?, Video::open(&args.b)?);
    let [w, h] = a.size.map(|s| s as f64 / a.size[0].min(a.size[1]) as f64 * SHORT as f64).map(|s| s.round() as usize);
    if a.size[0] * b.size[1] != a.size[1] * b.size[0] {
        let [[aw, ah], [bw, bh]] = [a.size, b.size];
        return Err(usage(format_args!("a picture of {aw} x {ah} and one of {bw} x {bh} have not the same shape")));
    }
    if args.card {
        a.on_the_card()?;
        b.on_the_card()?;
    }
    let (mut pa, mut pb) = (a.shrunk([w, h])?, b.shrunk([w, h])?);
    let (mut x, mut y) = (vec![0; w * h * 3], vec![0; w * h * 3]);
    for _ in 0..args.first {
        if !pb.next(&mut y)? {
            return Err(usage(format_args!("--first {}: {} ends before it", args.first, args.b.display())));
        }
    }
    let (mut n, mut sum) = (0, 0.0);
    let mut found: Vec<Stretch> = Vec::new();
    while pa.next(&mut x)? && pb.next(&mut y)? {
        let (share, mean) = differ(&x, &y, w);
        let f = n + args.first;
        if share > SHARE {
            match found.last_mut() {
                Some(s) if f - s.to < NEAR => {
                    s.to = f;
                    if share > s.worst.1 {
                        s.worst = (f, share);
                    }
                }
                _ => found.push(Stretch { from: f, to: f, worst: (f, share) }),
            }
        }
        sum += mean;
        n += 1;
    }
    ensure!(n > 0, "{} and {} have no frame in common", args.a.display(), args.b.display());
    let one = |s: &Stretch| json!({"from": s.from, "to": s.to, "at_frame": s.worst.0, "share": s.worst.1});
    let report = json!({
        "a": text(&args.a), "b": text(&args.b), "frames": n, "mean": sum / n as f64,
        "differ": found.iter().map(one).collect::<Vec<_>>(),
    });
    Ok(Answer { report, ok: true })
}
