//! Analyse a song span into a timeline (docs/design.md: Timeline). Times in the result are seconds from the span's start
//! (clip time 0). Grade B against `analyze`.
//!
//! The analysis runs on the span padded with `context` seconds of the song on each side (clamped to the file): tempo, bar
//! phase and the periodic line split need more than a short clip to be reliable (a 32 s clip alone can read the bar phase
//! half a bar off). Everything is then shifted and cropped to the clip.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use mk_base::np::{self, Mode, median, py_round};
use mk_base::pyjson::g;
use serde_json::{Map, Value, json};

use super::signal::{self as S, HOP, SR, Stereo};
use super::stems::{self, Stems};
use super::tokens::{Evidence, word_lines};
use super::words::{self, Line, Segment, Token};
use super::{wav2vec2, whisper};

/// A song window read for analysis: the clip plus `context` s of song on each side.
pub struct Window {
    pub mix: Stereo,
    /// Seconds of it before the clip.
    pub pre: f64,
    /// Seconds read in all (shorter than asked at the end of the file).
    pub span: f64,
}

/// The song span of a timeline (its `audio` block).
pub struct Span {
    pub file: PathBuf,
    pub start: f64,
    pub duration: f64,
    pub context: [f64; 2],
}

impl Span {
    /// The span a timeline was analysed on.
    pub fn of(tl: &Value) -> Result<Span> {
        let au = &tl["audio"];
        let missing: Vec<&str> = ["file", "start", "duration", "context"].into_iter().filter(|k| au.get(k).is_none()).collect();
        if !missing.is_empty() {
            bail!("the timeline has no audio.{}: run `mk timeline analyze`", missing.join(" / audio."));
        }
        let (Some(file), Some(start), Some(duration), Some(a), Some(b)) = (
            au["file"].as_str(),
            au["start"].as_f64(),
            au["duration"].as_f64(),
            au["context"][0].as_f64(),
            au["context"][1].as_f64(),
        ) else {
            bail!("the timeline's audio block is not one `mk timeline analyze` writes: run it again");
        };
        Ok(Span { file: file.into(), start, duration, context: [a, b] })
    }

    /// The window of the span with `context` s of song around it. Read the same way every time: the stem cache is keyed by a
    /// hash of these samples.
    pub fn read(&self, context: f64) -> Result<Window> {
        let pre = context.min(self.start);
        let mix = S::load(&self.file, self.start - pre, Some(self.duration + pre + context))?;
        let span = mix[0].len() as f64 / SR;
        Ok(Window { mix, pre, span })
    }

    /// The window the timeline was analysed on; an error when `context` is not the one it was analysed with (it would be new
    /// stems on a time base that is not the timeline's).
    pub fn window(&self, context: f64) -> Result<Window> {
        let w = self.read(context)?;
        let post = (w.span - w.pre - self.duration).max(0.0);
        if (w.pre - self.context[0]).abs() > 0.002 || (post - self.context[1]).abs() > 0.002 {
            bail!(
                "--context {} reads a window of [{:.3}, {post:.3}] s around the clip, the timeline was analysed on {}: pass \
                 the context given to `mk timeline analyze`",
                g(context),
                w.pre,
                json!(self.context)
            );
        }
        Ok(w)
    }
}

/// How the words are placed: by forced alignment, or on Whisper's own words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Align {
    Ctc,
    Tokens,
}

/// Where the words come from and how they are placed.
#[derive(Clone, Copy, Debug)]
pub struct Words<'a> {
    pub lyrics: Option<&'a Path>,
    /// Whisper's model.
    pub model: &'a str,
    pub language: &'a str,
    pub align: Align,
}

/// Lines with every time moved by -dt, keeping the words that lie inside [0, duration]; empty lines dropped.
fn shift_words(lines: Vec<Line>, dt: f64, duration: f64) -> Vec<Line> {
    let moved = |t: f64| py_round(t - dt, 3);
    lines
        .into_iter()
        .map(|mut ln| {
            for w in &mut ln.words {
                (w.start, w.end, w.voiced_end) = (moved(w.start), moved(w.end), moved(w.voiced_end));
                w.ctc_start = w.ctc_start.map(moved);
                w.whisper = w.whisper.map(|h| h.map(moved));
            }
            ln.words.retain(|w| w.start >= -0.02 && w.end <= duration + 0.02);
            Line::of(ln.words)
        })
        .filter(|ln| !ln.words.is_empty())
        .collect()
}

/// The clip's vocal in a window's stems.
fn cut(x: &[f32], pre: f64, duration: f64) -> &[f32] {
    &x[((pre * SR) as usize).min(x.len())..(((pre + duration) * SR) as usize).min(x.len())]
}

/// The timeline of a song span (see the module's text). `cache` holds the stems; `words` None: beats and loudness only.
/// `log` is told each stage as it starts.
pub fn analyse(
    audio: &Path,
    start: f64,
    duration: f64,
    fps: u32,
    cache: &Path,
    words: Option<Words>,
    context: f64,
    log: &mut dyn FnMut(&str),
) -> Result<Value> {
    let span = Span { file: audio.into(), start, duration, context: [0.0; 2] };
    let Window { mix, pre, span: total } = span.read(context)?;
    let post = (total - pre - duration).max(0.0);
    log("stems");
    let st = stems::stems(&mix, cache)?;
    let [drums, bass, other, voc] = Stems::NAMES.map(|n| S::mono(st.get(n).expect("a separation has the four stems")));

    // Beats: the kick and snare bands of the drum stem (hi-hats subdivide the beat and pull the tempo up an octave) plus the
    // bass. Window times; shifted to clip times at the end.
    let mut env = S::onset_envelope(&drums, 30.0, 2500.0, 24);
    for (e, b) in env.iter_mut().zip(S::onset_envelope(&bass, 30.0, 400.0, 24)) {
        *e += 0.5 * b;
    }
    let top = env.iter().copied().fold(0.0, f64::max) + 1e-12;
    env.iter_mut().for_each(|e| *e /= top);
    let mut period = S::tempo(&env);
    let mut beats = S::track_beats(&env, period);
    let grid = S::fit_grid(&beats);
    if let Some(g) = &grid {
        period = g.period;
        let first = (-g.phase / period).ceil() as i64;
        beats = (first..=((total - g.phase) / period) as i64).map(|k| g.phase + period * k as f64).collect();
    }
    let kick = S::onset_envelope(&drums, 30.0, 150.0, 6);
    let harmony: Vec<f32> = bass.iter().zip(&other).map(|(a, b)| a + b).collect();
    let harm = S::harmonic_change(&S::chroma_per_beat(&harmony, &beats));
    let (first, contrast) = S::downbeat_phase(&beats, &kick, Some(&harm));
    let in_clip = |v: &mut dyn Iterator<Item = f64>| -> Vec<f64> {
        v.map(|b| b - pre).filter(|b| (0.0..=duration).contains(b)).map(|b| py_round(b, 3)).collect()
    };

    // Loudness per frame of the clip, relative to the clip's loudest moment.
    let hop_at = |t: f64| (t / HOP) as usize;
    let per_frame = |x: &[f32]| -> Vec<f64> {
        let db = S::rms_db(x, SR, HOP);
        let (h0, h1) = (hop_at(pre), hop_at(pre + duration));
        let h0 = h0.min(db.len() - 1);
        let top = db[h0..h1.max(h0 + 1).min(db.len())].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let n = np::rint(duration * fps as f64) as usize;
        let level = |f: usize| {
            let a = hop_at(pre + f as f64 / fps as f64).min(db.len() - 1);
            let b = hop_at(pre + (f + 1) as f64 / fps as f64).max(a + 1).min(db.len());
            let mean = db[a..b].iter().map(|v| 10f64.powf((v - top) / 10.0)).sum::<f64>() / (b - a) as f64;
            10.0 * (mean + 1e-12).log10()
        };
        let mut v: Vec<f64> = (0..n).map(level).collect();
        if let (Some(&a), Some(&b)) = (v.first(), v.last()) {
            v.insert(0, a);
            v.push(b);
            v = np::convolve(&v, &[1.0 / 3.0; 3], Mode::Valid);
        }
        v.into_iter().map(|x| np::round(x, 2)).collect()
    };

    let mut out = json!({
        "fps": fps,
        "clip": {"start": 0.0, "end": py_round(duration, 3), "fps": fps},
        "audio": {"file": audio.to_string_lossy(), "start": start, "duration": duration,
                  "context": [py_round(pre, 3), py_round(post, 3)]},
        "bpm": py_round(60.0 / period, 3),
        "beat_s": py_round(period, 4),
        "beats": in_clip(&mut beats.iter().copied()),
        "downbeats": in_clip(&mut beats.iter().skip(first).step_by(4).copied()),
        "grid": grid.map(|g| json!({"period": py_round(g.period, 5),
                                    "phase": py_round(np::py_mod(g.phase - pre, g.period), 4),
                                    "resid_ms": py_round(g.resid_ms, 1)})),
        "downbeat_contrast": py_round(contrast, 2),
        "vocal_db": per_frame(&voc),
        "energy_db": per_frame(&S::mono(&mix)),
        "drums_db": per_frame(&drums),
    });

    // Whisper hears the whole window (better phrase splits); a lyrics file is aligned on the clip only.
    if let Some(w) = words {
        let (v, t0, length) = match w.lyrics {
            Some(_) => (cut(&voc, pre, duration), 0.0, duration),
            None => (&voc[..], pre, total),
        };
        let v16 = S::resample_16k(v);
        log("whisper");
        let whisper::Hearing { segments: heard, bare } = whisper::transcribe(&v16, w.model, w.language)?;
        let lines = match w.lyrics {
            Some(path) => words::lines_from_file(path)?,
            None => words::lines_from_whisper(&heard),
        };
        log("align");
        let (mut placed, mut stats) = match w.align {
            Align::Tokens => word_lines(&lines, &flat_tokens(&heard), &Evidence::of(v, SR), length)?,
            Align::Ctc => {
                words::word_timeline(v, SR, &lines, length, &heard, |w, a, b| wav2vec2::align(&v16, w, a, b))?
            }
        };
        if w.lyrics.is_none() {
            placed = words::resplit_periodic(placed);
            let bare = bare.iter().filter(|b| b.end > t0 && b.start < t0 + duration);
            let bare: Vec<Value> = bare
                .map(|b| json!({"start": py_round(b.start - t0, 2), "end": py_round(b.end - t0, 2), "sung_s": py_round(b.sung, 1), "without_a_word_s": py_round(b.without, 1)}))
                .collect();
            if !bare.is_empty() {
                stats["bare"] = bare.into();
            }
        }
        out["lines"] = json!(shift_words(placed, t0, duration));
        let source = if w.lyrics.is_some() { "lyrics file" } else { "whisper" };
        out["words_source"] = json!(format!("{source}{}", if w.align == Align::Tokens { ", placed on whisper tokens" } else { "" }));
        out["word_stats"] = stats;
    }
    let (onsets, meta) = stem_onsets(&st, pre, duration, &["other"], S::ONSET_LO, S::ONSET_HI)?;
    out["onsets"] = onsets.into();
    out["onsets_meta"] = meta.into();
    Ok(out)
}

fn flat_tokens(heard: &[Segment]) -> Vec<Token> {
    heard.iter().flat_map(|s| s.words.iter().cloned()).collect()
}

/// The note onsets ([`S::band_onsets`]) of the named stems of an analysed window as a timeline stores them: per stem the
/// clip seconds inside [0, duration], to the ms; and per stem `band` (Hz), `latency_ms` (how early the detector's flux peaks
/// on a synthetic pluck; already removed from the times) and `strength` (dB per onset: the biggest rise of its strum).
pub fn stem_onsets(
    st: &Stems,
    pre: f64,
    duration: f64,
    names: &[&str],
    lo: f64,
    hi: f64,
) -> Result<(Map<String, Value>, Map<String, Value>)> {
    let latency = S::onset_latency(SR, lo, hi);
    let (mut onsets, mut meta) = (Map::new(), Map::new());
    for name in names {
        let Some(stem) = st.get(name) else {
            bail!("no stem '{name}' (have bass, drums, other, vocals)");
        };
        let (t, s) = S::band_onsets(&S::mono(stem), SR, S::Onsets::band(lo, hi), latency);
        let kept: Vec<(f64, f64)> =
            t.iter().map(|t| t - pre).zip(s).filter(|(t, _)| (0.0..=duration).contains(t)).collect();
        onsets.insert(name.to_string(), json!(kept.iter().map(|k| py_round(k.0, 3)).collect::<Vec<_>>()));
        let strength: Vec<f64> = kept.iter().map(|k| py_round(k.1, 1)).collect();
        meta.insert(
            name.to_string(),
            json!({"band": [lo, hi], "latency_ms": py_round(latency * 1000.0, 2), "strength": strength}),
        );
    }
    Ok((onsets, meta))
}

/// [`stem_onsets`] for an existing timeline from its cached stems.
pub fn timeline_onsets(
    tl: &Value,
    cache: &Path,
    names: &[&str],
    lo: f64,
    hi: f64,
    context: f64,
    log: &mut dyn FnMut(&str),
) -> Result<(Map<String, Value>, Map<String, Value>)> {
    let span = Span::of(tl)?;
    let w = span.window(context)?;
    log("stems");
    stem_onsets(&stems::stems(&w.mix, cache)?, w.pre, span.duration, names, lo, hi)
}

/// Whisper's words in `tl`'s clip seconds from `src`, a timeline `analyse` wrote without a lyrics file (its words are what
/// Whisper heard, its `whisper` times Whisper's own) over any span of the same song.
pub fn whisper_tokens(src: &Value, tl: &Value) -> Result<Vec<Token>> {
    if src["words_source"] != "whisper" {
        bail!("its words are not Whisper's (words_source is not \"whisper\"): analyse without --lyrics");
    }
    let (Some(a), Some(b)) = (src["audio"]["start"].as_f64(), tl["audio"]["start"].as_f64()) else {
        bail!("no audio.start to put its times on the clip's");
    };
    let mut out = Vec::new();
    for ln in src["lines"].as_array().into_iter().flatten() {
        for w in serde_json::from_value::<Line>(ln.clone())?.words {
            let [start, end] = w.whisper.unwrap_or([w.start, w.end]);
            out.push(Token { text: w.text, start: start + a - b, end: end + a - b });
        }
    }
    out.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(out)
}

/// A copy of the timeline `tl` with its `lines` re-timed on Whisper's tokens: `lines` the known words, `tokens` in clip
/// seconds, or None to transcribe the clip's vocal with `model`.
#[allow(clippy::too_many_arguments)]
pub fn timeline_words(
    tl: &Value,
    cache: &Path,
    lines: &[Vec<String>],
    tokens: Option<Vec<Token>>,
    model: &str,
    language: &str,
    context: f64,
    log: &mut dyn FnMut(&str),
) -> Result<Value> {
    let span = Span::of(tl)?;
    let w = span.read(context)?;
    if (w.pre - span.context[0]).abs() > 0.002 {
        bail!("--context {} is not the one the timeline was analysed with ({})", g(context), json!(span.context));
    }
    log("stems");
    let voc = S::mono(stems::stems(&w.mix, cache)?.get("vocals").expect("a separation has the four stems"));
    let voc = cut(&voc, w.pre, span.duration);
    let mut tokens = match tokens {
        Some(t) => t,
        None => {
            log("whisper");
            flat_tokens(&whisper::transcribe(&S::resample_16k(voc), model, language)?.segments)
        }
    };
    tokens.retain(|t| -1.0 <= t.start && t.start <= span.duration + 1.0);
    log("align");
    let (placed, stats) = word_lines(lines, &tokens, &Evidence::of(voc, SR), span.duration)?;
    let mut out = tl.clone();
    out["lines"] = json!(placed);
    out["words_source"] = json!("lyrics file, placed on whisper tokens");
    out["word_stats"] = stats;
    Ok(out)
}

/// The numbers of a JSON list.
pub fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()
}

/// Numbers on how onsets sit on the 8th-note grid of the beats (between the first and the last beat; the grid is every beat
/// and the midpoint to the next): `count` (all onsets), `per_beat`, `offset_ms` = {median, mad, p95} of the signed distance
/// to the nearest 8th (positive: after it; the MAD is the robust spread; p95 is of the absolute distance), `empty_8ths`
/// (grid points with no onset within a quarter of the 8th's length, the grid shifted by the median offset) and `off_8th`
/// (onsets farther than that from every grid point).
pub fn onset_stats(times: &[f64], beats: &[f64]) -> Value {
    const TOL: f64 = 0.25;
    let mut beats = beats.to_vec();
    beats.sort_by(f64::total_cmp);
    let mut grid: Vec<f64> = beats.windows(2).flat_map(|b| [b[0], (b[0] + b[1]) / 2.0]).collect();
    grid.extend(beats.last());
    let mut t = times.to_vec();
    t.sort_by(f64::total_cmp);
    t.retain(|t| grid.len() > 1 && *t >= grid[0] && *t <= grid[grid.len() - 1]);
    if t.is_empty() {
        return json!({"count": times.len()});
    }
    // The grid point nearest to a time, the grid moved by `by`.
    let nearest = |t: f64, by: f64| {
        let j = np::searchsorted(&grid, t - by).clamp(1, grid.len() - 1);
        if t - by - grid[j - 1] <= grid[j] - (t - by) { j - 1 } else { j }
    };
    let off: Vec<f64> = t.iter().map(|&t| t - grid[nearest(t, 0.0)]).collect();
    let med = median(&off);
    let spread: Vec<f64> = off.iter().map(|o| (o - med).abs()).collect();
    let far: Vec<f64> = off.iter().map(|o| o.abs()).collect();
    let length = |j: usize| TOL * (grid[j.min(grid.len() - 2) + 1] - grid[j.min(grid.len() - 2)]);
    let empty = (0..grid.len() - 1)
        .filter(|&j| !t.iter().any(|t| (t - (grid[j] + med)).abs() <= length(j)))
        .count();
    let stray = t.iter().filter(|&&t| {
        let j = nearest(t, med);
        (t - (grid[j] + med)).abs() > length(j)
    });
    let ms = |v: f64| py_round(v * 1000.0, 1);
    json!({
        "count": times.len(),
        "per_beat": py_round(t.len() as f64 / ((grid.len() - 1) as f64 / 2.0), 2),
        "offset_ms": {"median": ms(med), "mad": ms(median(&spread)), "p95": ms(np::percentile(&far, 95.0))},
        "empty_8ths": empty,
        "off_8th": stray.count(),
    })
}

/// Numbers only (no text): what an agent needs to check a timeline.
pub fn summary(tl: &Value) -> Value {
    let count = |k: &str| tl[k].as_array().map_or(0, Vec::len);
    let beats = numbers(&tl["beats"]);
    let lines: Vec<Value> = tl["lines"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, ln)| {
            let words = ln["words"].as_array().map_or(0, Vec::len);
            json!({"line": i + 1, "words": words, "start": ln["start"], "end": ln["end"]})
        })
        .collect();
    let onsets: Map<String, Value> =
        tl["onsets"].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), onset_stats(&numbers(v), &beats))).collect();
    json!({
        "bpm": tl["bpm"], "beats": count("beats"), "downbeats": count("downbeats"), "grid": tl["grid"],
        "downbeat_contrast": tl["downbeat_contrast"], "lines": lines, "words_source": tl["words_source"],
        "word_stats": tl["word_stats"], "onsets": (!onsets.is_empty()).then_some(onsets),
    })
}
