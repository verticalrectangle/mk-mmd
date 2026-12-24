//! Measures of a finished video file, for whoever checks a film before a person sees it: how often the picture
//! flashes and where on it the light changes ([`flash`], [`map`]), how the sound meets itself where a loop joins
//! ([`join`]), the stills and sheets a person steps through ([`sheet`]), and where two films differ ([`compare`]).
//!
//! `ffmpeg` decodes, and hands the frames over a pipe ([`video`]); one frame is in memory at a time. A measure returns an
//! [`Answer`]; printing it and ending the process is the program's.

pub mod compare;
pub mod flash;
pub mod join;
pub mod map;
mod picture;
pub mod sheet;
pub mod video;

use std::fmt;
use std::path::Path;

use anyhow::Result;
use mk_base::project::parse_frames;
use serde_json::Value;

/// What a measure found.
pub struct Answer {
    pub report: Value,
    /// false: a limit is broken (the exit code is 1)
    pub ok: bool,
}

/// A mistake in how a measure was asked for (the exit code is 2).
#[derive(Debug)]
pub struct Usage(pub String);

impl fmt::Display for Usage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Usage {}

pub(crate) fn usage(said: impl fmt::Display) -> anyhow::Error {
    Usage(said.to_string()).into()
}

const HELP: &str = "\
Measure an encoded video, and cut stills from it. Frames count from 0, the video's own first frame.

  flashes  how many times a second the picture flashes, and where on it
  loop     the sound where a loop meets itself
  stills   frames on a sheet, or each in a file
  compare  the frames in which two videos differ

Judge the full-size encode: a half-size one reads other numbers and hides faults.
None of these makes a film safe for a photosensitive viewer.
";

/// measures of an encoded video: flashes, a loop's join, stills and sheets, two videos compared
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(clap::Subcommand, Debug)]
pub enum Action {
    Flashes(flash::Args),
    Loop(join::Args),
    Stills(sheet::Args),
    Compare(compare::Args),
}

pub fn run(args: Args) -> Result<Answer> {
    match args.action {
        Action::Flashes(a) => flash::run(a),
        Action::Loop(a) => join::run(a),
        Action::Stills(a) => sheet::run(a),
        Action::Compare(a) => compare::run(a),
    }
}

/// The frames of a `181:280:5,300` (a range holds its end), as the other commands read it.
pub(crate) fn frames(spec: &str) -> Result<Vec<usize>> {
    let whole = |f: f64| {
        if f < 0.0 || f.fract() != 0.0 {
            return Err(usage(format_args!("frame {f}: a video's frames are whole numbers from 0")));
        }
        Ok(f as usize)
    };
    parse_frames(spec, None).map_err(|e| usage(format_args!("{e:#}")))?.into_iter().map(whole).collect()
}

/// A path as a report shows it.
pub(crate) fn text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}
