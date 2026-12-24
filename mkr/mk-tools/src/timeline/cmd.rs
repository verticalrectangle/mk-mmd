//! `mk timeline`: its arguments, and what each action reads, writes and prints.

use std::path::{Path, PathBuf};

use anyhow::Result;
use mk_base::project::Project;
use mk_base::pyjson::{self, Style};
use mk_base::{config, pyjson::Repr};
use serde_json::{Map, Value, json};

use super::analyze::{self as A, Align, Words};
use super::hits::{self as H, Kind, Lane, Lanes};
use super::signal::{ONSET_HI, ONSET_LO};
use super::words::lines_from_file;
use crate::common::{KEPT, OrUsage, ProjectArg, emit, make_room, read, usage, write};

const HELP: &str = "\
Analyse a song span into a timeline JSON (docs/design.md: Timeline): beats and downbeats (Demucs drum stem,
dynamic-programming beat tracker, constant grid when steady), per-frame vocal / mix / drum loudness, note onsets (when
each pluck or strum of the `other` stem starts, in clip seconds), and word timings (Whisper transcription or a lyrics
file you provide, aligned on the vocal stem with wav2vec2 CTC and snapped to the sung onsets; `--align tokens` places
them on Whisper's own words instead, see `words` below). Lines are numbered from 1, words from 1 within a line; the
printed summary never contains lyric text.

The networks run on the graphics card; their published weights are fetched once, into the Hugging Face cache. In a
project, defaults come from [audio] (file, start) and [project] (duration, fps), and the result goes to
audio/timeline.json.

`onsets` recomputes the note onsets of a stem into an EXISTING timeline from the cached Demucs stems: the song span is
read again the way `analyze` read it (the file's audio block; pass the same --context, default 20), so the stem cache
hits. It sets `onsets` and `onsets_meta` for that stem and nothing else in the file, and prints numbers only: the
count, onsets per beat and how they sit on the 8th-note grid of the beats (median offset and spread in ms, empty 8ths,
onsets between 8ths). --lo/--hi (Hz) is the band whose energy rises are the onsets (default 800-6000: pick noise and
string harmonics).

`words` re-times the words of an EXISTING timeline and leaves every other key as it was: the known lines (--lyrics,
default the timeline's own) are matched to Whisper's tokens by a monotone alignment and each word is put on a sung
onset of the vocal stem near its token (Whisper's word ends sit on the next sung onset, its starts drift), no word of a
line after a pause, a delay's echo not taken for a new word. It is the way out when CTC put a repeated line on the wrong
repeat or a line in a vocal gap. Tokens come from --tokens (a timeline that `analyze` wrote WITHOUT --lyrics,
words_source \"whisper\", over any span holding the clip: it is shifted by the two audio starts) or from a fresh Whisper
run on the clip. Prints numbers only.

`hits` writes the hit lanes of a timeline's song span, from the same cached stems, to a hits file (`[audio] hits`,
default audio/hits.json): when the drums are struck (kick, snare, hat: {t, db}), when the mix or the bass falls silent
(stop, bass_out: {t, dur, db}) and the notes of the `other` stem with their pitch (notes: {t, db, midi}), in clip
seconds. --lane / --gap / --notes add lanes or replace the default of the same name; it prints numbers only.

Examples:
  mk timeline analyze                                # the project's clip
  mk timeline analyze song.flac --start 12.0 --duration 40 --out /tmp/tl.json
  mk timeline analyze --lyrics lyrics.txt            # your own line breaks
  mk timeline show audio/timeline.json               # numbers only
  mk timeline onsets                                 # the project's timeline: stem other, 800-6000 Hz
  mk timeline onsets --timeline /tmp/tl.json --stem other --lo 1000 --hi 5000
  mk timeline hits                                   # audio/hits.json: kick, snare, hat, stop, bass_out, notes
  mk timeline hits --lane clap=drums:1000-4000 --gap breath=vocals:12:0.15
  mk timeline words --lyrics lyrics.txt --tokens audio/whisper_tl.json --out audio/timeline_lyrics.json
";

/// analyse a song span (beats, loudness, note onsets, word timings)
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    #[command(subcommand)]
    pub action: Action,
}

#[derive(clap::Subcommand, Debug)]
pub enum Action {
    /// analyse audio into a timeline
    Analyze(Analyze),
    /// summarise a timeline (numbers only)
    Show {
        /// timeline JSON (default: the project's audio/timeline.json)
        path: Option<PathBuf>,
        #[command(flatten)]
        project: ProjectArg,
    },
    /// recompute note onsets of a stem into an existing timeline
    Onsets(Onsets),
    /// hit lanes of a timeline's span (drums, stops, notes) into a hits file
    Hits(Hits),
    /// re-time the words of an existing timeline on Whisper's tokens
    Words(Retime),
}

#[derive(clap::Args, Debug)]
pub struct Analyze {
    /// the song file (default: [audio] file of mk.toml)
    pub audio: Option<PathBuf>,
    /// song seconds at clip time 0 (default: [audio] start, else 0)
    #[arg(long, allow_negative_numbers = true)]
    pub start: Option<f64>,
    /// clip seconds to analyse (default: the project's duration)
    #[arg(long)]
    pub duration: Option<f64>,
    /// frames per second of the per-frame loudness series (default: the project's, else 30)
    #[arg(long)]
    pub fps: Option<u32>,
    /// text file, one sung line per line (never printed)
    #[arg(long)]
    pub lyrics: Option<PathBuf>,
    /// beats and loudness only: no transcription, no word timings
    #[arg(long)]
    pub no_words: bool,
    /// how the words are placed: wav2vec2 CTC forced alignment, or on Whisper's tokens (the same as `words`)
    #[arg(long, value_enum, default_value_t = Align::Ctc)]
    pub align: Align,
    #[command(flatten)]
    pub whisper: Whisper,
    /// seconds of song analysed on each side of the clip for tempo, bar phase and lines
    #[arg(long, default_value_t = 20.0)]
    pub context: f64,
    /// timeline JSON to write (default: <project>/audio/timeline.json)
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[command(flatten)]
    pub project: ProjectArg,
}

/// How the words are heard.
#[derive(clap::Args, Debug)]
pub struct Whisper {
    /// Whisper model for the transcription
    #[arg(long, default_value = "large-v3")]
    pub model: String,
    /// language of the words
    #[arg(long, default_value = "en")]
    pub language: String,
}

/// An existing timeline, and how its song span was read.
#[derive(clap::Args, Debug)]
pub struct Existing {
    /// timeline JSON (default: the project's audio/timeline.json)
    #[arg(long)]
    pub timeline: Option<PathBuf>,
    /// the --context given to analyze: the stem cache is keyed by the song span
    #[arg(long, default_value_t = 20.0)]
    pub context: f64,
    #[command(flatten)]
    pub project: ProjectArg,
}

#[derive(clap::Args, Debug)]
pub struct Onsets {
    /// Demucs stem, repeatable (default other)
    #[arg(long, value_parser = super::stems::Stems::NAMES)]
    pub stem: Vec<String>,
    /// band floor, Hz
    #[arg(long, default_value_t = ONSET_LO)]
    pub lo: f64,
    /// band ceiling, Hz
    #[arg(long, default_value_t = ONSET_HI)]
    pub hi: f64,
    #[command(flatten)]
    pub of: Existing,
}

#[derive(clap::Args, Debug)]
pub struct Hits {
    /// hits JSON to write (default: audio/hits.json beside the project's timeline)
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// an onset lane of a stem's band (stems: drums, bass, other, vocals, mix), repeatable
    #[arg(long, value_name = "NAME=STEM:LO-HI")]
    pub lane: Vec<String>,
    /// a lane of the times a stem falls DROP_DB under its running median for SECONDS, repeatable
    #[arg(long, value_name = "NAME=STEM:DROP_DB:SECONDS")]
    pub gap: Vec<String>,
    /// a lane of note onsets with their pitch, repeatable
    #[arg(long, value_name = "NAME=STEM:LO-HI")]
    pub notes: Vec<String>,
    #[command(flatten)]
    pub of: Existing,
}

#[derive(clap::Args, Debug)]
pub struct Retime {
    /// text file, one sung line per line (default: the timeline's own lines; never printed)
    #[arg(long)]
    pub lyrics: Option<PathBuf>,
    /// a timeline JSON with words_source "whisper" to take Whisper's words from (default: transcribe the clip's vocal now)
    #[arg(long)]
    pub tokens: Option<PathBuf>,
    #[command(flatten)]
    pub whisper: Whisper,
    /// timeline JSON to write (default: --timeline itself)
    #[arg(long)]
    pub out: Option<PathBuf>,
    #[command(flatten)]
    pub of: Existing,
}

/// The analysis's stages (stems, whisper, align) on stderr as `timeline: NAME` lines: the Brief tab shows them while it
/// waits. Never lyric text.
fn stage(what: &str) {
    eprintln!("timeline: {what}");
}

/// The folder the separated stems are kept in.
fn stem_cache(proj: Option<&Project>) -> Result<PathBuf> {
    Ok(match proj {
        Some(p) => p.mk_dir()?.join("cache/timeline"),
        None => config::cache_dir()?.join("timeline"),
    })
}

fn load(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&read(path)?)?)
}

/// A timeline that is there, with its song.
struct Timeline {
    path: PathBuf,
    data: Value,
    cache: PathBuf,
}

impl Existing {
    fn open(&self) -> Result<Timeline> {
        let proj = self.project.find()?;
        let own = || proj.as_ref().map(|p| p.root.join("audio/timeline.json"));
        let path = self.timeline.as_ref().map(config::resolve).or_else(own).filter(|p| p.exists());
        let path = path.ok_or_else(|| {
            usage("no timeline file: pass --timeline (or run inside a project with audio/timeline.json)")
        })?;
        let data = load(&path)?;
        let audio = data["audio"]["file"].as_str().filter(|a| !a.is_empty());
        let audio = audio.ok_or_else(|| usage("the timeline has no audio block: run `mk timeline analyze`"))?;
        if !config::resolve(audio).exists() {
            return Err(usage(format_args!("{audio} (the audio the timeline was analysed from) not found")));
        }
        Ok(Timeline { path, cache: stem_cache(proj.as_ref())?, data })
    }
}

fn onsets(a: &Onsets) -> Result<()> {
    let mut t = a.of.open()?;
    let stems: Vec<&str> = if a.stem.is_empty() { vec!["other"] } else { a.stem.iter().map(String::as_str).collect() };
    let (new, meta) = A::timeline_onsets(&t.data, &t.cache, &stems, a.lo, a.hi, a.of.context, &mut stage).or_usage()?;
    let beats = A::numbers(&t.data["beats"]);
    let mut said = Map::new();
    for (stem, times) in &new {
        let mut s = A::onset_stats(&A::numbers(times), &beats);
        s["band"] = meta[stem]["band"].clone();
        s["latency_ms"] = meta[stem]["latency_ms"].clone();
        said.insert(stem.clone(), s);
    }
    for (key, add) in [("onsets", new), ("onsets_meta", meta)] {
        // the other stems' stay
        match t.data[key].as_object_mut() {
            Some(have) => have.extend(add),
            None => t.data[key] = Value::Object(add),
        }
    }
    write(&t.path, pyjson::dumps(&t.data, KEPT)?)?;
    emit(&json!({"timeline": t.path, "onsets": said}))
}

fn hits(a: &Hits) -> Result<()> {
    let t = a.of.open()?;
    let mut lanes = Lanes::default();
    for (kind, given) in [(Kind::Onsets, &a.lane), (Kind::Gaps, &a.gap), (Kind::Notes, &a.notes)] {
        for text in given {
            lanes.set(Lane::parse(text, kind).or_usage()?);
        }
    }
    let got = H::timeline_hits(&t.data, &t.cache, a.of.context, &lanes, &mut stage).or_usage()?;
    let out = a.out.as_ref().map_or_else(|| t.path.with_file_name("hits.json"), config::resolve);
    make_room(&out)?;
    write(&out, pyjson::dumps(&H::to_json(&lanes, &got), Style::indented(1))?)?;
    let said = H::summary(&lanes, &got, &A::numbers(&t.data["beats"]));
    emit(&json!({"out": out, "timeline": t.path, "lanes": said}))
}

/// The timeline written, and its summary printed.
fn keep(tl: &Value, out: &Path) -> Result<()> {
    make_room(out)?;
    write(out, pyjson::dumps(tl, KEPT)?)?;
    let mut said = Map::from_iter([("out".to_owned(), json!(out))]);
    if let Value::Object(s) = A::summary(tl) {
        said.extend(s);
    }
    emit(&said)
}

fn words(a: &Retime) -> Result<()> {
    let t = a.of.open()?;
    let tokens = match &a.tokens {
        None => None,
        Some(p) => {
            let src = load(&config::resolve(p))?;
            Some(A::whisper_tokens(&src, &t.data).map_err(|e| usage(format_args!("{}: {e}", p.display())))?)
        }
    };
    let own = || {
        let lines = t.data["lines"].as_array().into_iter().flatten();
        let text = |w: &Value| w["text"].as_str().unwrap_or_default().to_owned();
        lines.map(|l| l["words"].as_array().into_iter().flatten().map(text).collect()).collect()
    };
    let lines: Vec<Vec<String>> = match &a.lyrics {
        Some(p) => lines_from_file(p)?,
        None => own(),
    };
    if lines.iter().all(Vec::is_empty) {
        return Err(usage("no words to place: give --lyrics (the timeline has no lines)"));
    }
    let w = &a.whisper;
    let new = A::timeline_words(&t.data, &t.cache, &lines, tokens, &w.model, &w.language, a.of.context, &mut stage);
    keep(&new.or_usage()?, &a.out.as_ref().map_or(t.path, config::resolve))
}

fn analyze(a: &Analyze) -> Result<()> {
    let proj = a.project.find()?;
    let set = proj.as_ref().and_then(|p| p.data.get("audio")).and_then(toml::Value::as_table);
    let file = || set.and_then(|t| t.get("file")).and_then(toml::Value::as_str).map(PathBuf::from);
    let audio = a.audio.clone().or_else(file).ok_or_else(|| usage("give AUDIO or set [audio] file in mk.toml"))?;
    let audio = config::expand(audio);
    if !audio.exists() {
        return Err(usage(format_args!("{} not found", audio.display())));
    }
    let start = match set.and_then(|t| t.get("start")) {
        _ if a.start.is_some() => a.start.unwrap_or_default(),
        None => 0.0,
        v @ Some(given) => crate::common::number(v)
            .ok_or_else(|| usage(format_args!("[audio] start = {}: expected a number", given.repr())))?,
    };
    let duration = a.duration.or(proj.as_ref().map(|p| p.duration)).filter(|d| *d != 0.0);
    let duration = duration.ok_or_else(|| usage("give --duration (or run inside a project)"))?;
    let fps = a.fps.filter(|f| *f > 0).unwrap_or_else(|| proj.as_ref().map_or(30, |p| p.fps as u32));
    let out = a.out.clone().or_else(|| proj.as_ref().map(|p| p.root.join("audio/timeline.json")));
    let out = out.ok_or_else(|| usage("give --out (or run inside a project)"))?;
    let words = (!a.no_words).then_some(Words {
        lyrics: a.lyrics.as_deref(),
        model: &a.whisper.model,
        language: &a.whisper.language,
        align: a.align,
    });
    let made = A::analyse(&audio, start, duration, fps, &stem_cache(proj.as_ref())?, words, a.context, &mut stage)?;
    for b in made["word_stats"]["bare"].as_array().into_iter().flatten() {
        eprintln!(
            "  no text fits the voice from {} to {} s: {} of {} sung seconds have no word (missed, or sung without words; \
             --lyrics gives the known lines)",
            b["start"], b["end"], b["without_a_word_s"], b["sung_s"]
        );
    }
    keep(&made, &out)
}

pub fn run(args: Args) -> Result<()> {
    match args.action {
        Action::Analyze(a) => analyze(&a),
        Action::Onsets(a) => onsets(&a),
        Action::Hits(a) => hits(&a),
        Action::Words(a) => words(&a),
        Action::Show { path, project } => {
            let own = || project.find().map(|p| p.map(|p| p.root.join("audio/timeline.json")));
            let path = match path {
                Some(p) => Some(p),
                None => own()?,
            };
            let path = path.filter(|p| p.exists()).ok_or_else(|| usage("no timeline file"))?;
            emit(&A::summary(&load(&path)?))
        }
    }
}
