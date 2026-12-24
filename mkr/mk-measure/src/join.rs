//! The coded sound where a loop meets itself: a click would be a step from one sample to the next far over the usual ones, a
//! gap a dip in the level.

use std::path::PathBuf;

use anyhow::Result;
use mk_base::np::percentile;
use serde_json::json;

use crate::video::Video;
use crate::{Answer, text, usage};

/// Samples a second everything is measured at.
const RATE: usize = 48000;
/// Samples kept before and after a join: half a second, and one for the last step.
const KEPT: usize = RATE / 2 + 1;
/// Samples in 2 ms and in 25 ms.
const NEAR: usize = 96;
const PART: usize = RATE / 40;
/// Parts of 25 ms told before and after a join.
const PARTS: usize = 4;

const HELP: &str = "\
The coded sound where a loop meets itself, measured on a file that holds it several times over, as a player would play it
round (or on one round: its end against its own start).

  step        the biggest step from one sample to the next within 2 ms of the join
  usual_step  the step only one in a thousand is over, in the second around the join: a step far over it is a click
  level_db    the level of each 25 ms from 100 ms before the join to 100 ms after it: a dip is a gap
  change_db   the 25 ms after the join against the 25 ms before it

Examples:
  mk video loop out/film_x3.mp4                 # three rounds in one file: two joins
  mk video loop out/film.mp4 --rounds 1         # the end of one round against its start
";

/// the sound where a loop meets itself
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    /// the encoded loop
    pub video: PathBuf,
    /// how many times the file holds it
    #[arg(long, value_name = "N", default_value_t = 3)]
    pub rounds: usize,
}

type Sample = [f32; 2];

/// The sound around one join.
struct Around {
    /// where in the file its samples come from, and where in `sound` they go
    parts: Vec<(usize, usize, usize)>,
    sound: Vec<Sample>,
}

fn db(sound: &[Sample]) -> f64 {
    let sum: f64 = sound.iter().flatten().map(|v| (*v as f64).powi(2)).sum();
    20.0 * ((sum / (2 * sound.len()) as f64).sqrt() + 1e-9).log10()
}

/// To a tenth; the sum turns a minus nought into nought.
fn tenth(v: f64) -> f64 {
    (v * 10.0).round() / 10.0 + 0.0
}

pub fn run(args: Args) -> Result<Answer> {
    let video = Video::open(&args.video)?;
    let (name, rounds) = (args.video.display(), args.rounds);
    let frames = video.count()?;
    if rounds == 0 || !frames.is_multiple_of(rounds) {
        return Err(usage(format_args!("--rounds {rounds}: {name} has {frames} frames, not {rounds} rounds of the same length")));
    }
    if !video.sound {
        return Err(usage(format_args!("{name}: it has no sound")));
    }
    let round = ((frames / rounds) as f64 * RATE as f64 / video.fps).round_ties_even() as usize;
    if round < 2 * KEPT {
        return Err(usage(format_args!("{name}: a round is shorter than a second")));
    }
    // one round is joined to itself: its end, then its start
    let parts = |j: usize| match rounds {
        1 => vec![(round - KEPT, 0, KEPT), (0, KEPT, KEPT)],
        _ => vec![(j * round - KEPT, 0, 2 * KEPT)],
    };
    let around = |j| Around { parts: parts(j), sound: vec![[0.0; 2]; 2 * KEPT] };
    let mut joins: Vec<Around> = (1..rounds.max(2)).map(around).collect();
    let rate = RATE.to_string();
    let mut pipe = video.pipe(&[], &["-vn", "-map", "0:a:0", "-ar", &rate, "-ac", "2"], 0)?;
    let mut bytes = vec![0u8; 1 << 18];
    let (mut length, mut loudest) = (0, 0f32);
    loop {
        let got = pipe.some(&mut bytes)?;
        let sound = bytes[..got].as_chunks::<8>().0;
        let one = |b: &[u8; 8]| [0, 4].map(|k| f32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]));
        loudest = sound.iter().flat_map(one).fold(loudest, |m, v| m.max(v.abs()));
        for Around { parts, sound: kept } in &mut joins {
            for (from, to, n) in parts {
                let range = (*from).max(length)..(*from + *n).min(length + sound.len());
                for i in range {
                    kept[*to + i - *from] = one(&sound[i - length]);
                }
            }
        }
        length += sound.len();
        if got < bytes.len() {
            break;
        }
    }
    pipe.end()?;
    let measured = joins.iter().enumerate().map(|(j, a)| {
        let steps: Vec<f64> = a.sound.windows(2).map(|w| (w[1][0] - w[0][0]).abs().max((w[1][1] - w[0][1]).abs()) as f64).collect();
        let near = steps[KEPT - NEAR - 1..KEPT + NEAR].iter().copied().fold(0.0, f64::max);
        let usual = percentile(&steps[KEPT - RATE / 2..KEPT + RATE / 2], 99.9);
        let levels: Vec<f64> = (0..2 * PARTS).map(|k| db(&a.sound[KEPT + k * PART - PARTS * PART..][..PART])).collect();
        json!({
            "frame": (j + 1) * frames / rounds,
            "step": near,
            "usual_step": usual,
            "level_db": levels.iter().map(|v| tenth(*v)).collect::<Vec<_>>(),
            "change_db": tenth(levels[PARTS] - levels[PARTS - 1]),
        })
    });
    let measured: Vec<_> = measured.collect();
    let report = json!({
        "video": text(&args.video),
        "rounds": rounds,
        "joins": measured,
        "samples": length,
        "samples_of_the_picture": round * rounds,
        "loudest": loudest,
    });
    Ok(Answer { report, ok: true })
}
