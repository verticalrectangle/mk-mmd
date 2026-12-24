//! Word timings from a vocal stem (grade B against `words`).
//!
//! Words come from a lyrics file when one is given (one line per sung line; blank lines ignored) and otherwise from
//! Whisper's own transcription, split into lines at its segment boundaries and at pauses. Either way the text is aligned to
//! the vocal stem with wav2vec2 CTC forced alignment, then each word start is snapped to the nearest strong vocal onset (or
//! the first sung sound after a breath when the word opens a phrase), moved back to the attack of the sound its first
//! letter sits in when the aligner put that letter well into it, and its end follows the voiced run. Whisper's own word
//! times are kept for comparison. Nothing here prints lyric text.

use std::path::Path;

use anyhow::{Context, Result};
use mk_base::np::{median, py_round, rint};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::difflib::matching_blocks;
use super::signal::{self as S, HOP};

/// A sung word (times in s).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// Where the sung sound ends.
    pub voiced_end: f64,
    /// Where the forced alignment put its first letter; None when it was placed on Whisper's tokens.
    pub ctc_start: Option<f64>,
    /// Whisper's own start and end of it.
    pub whisper: Option<[f64; 2]>,
}

/// A sung line; one without words has no times.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Line {
    pub words: Vec<Word>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<f64>,
}

impl Line {
    pub fn of(words: Vec<Word>) -> Self {
        let (start, end) = (words.first().map(|w| w.start), words.last().map(|w| w.voiced_end));
        Line { words, start, end }
    }
}

/// A word as Whisper heard it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Token {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// A stretch Whisper transcribed as one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub words: Vec<Token>,
}

/// A word's letters and apostrophes, lower case.
pub fn letters(w: &str) -> String {
    w.to_lowercase().chars().filter(|c| c.is_ascii_lowercase() || *c == '\'').collect()
}

/// Lines of words from Whisper's segments, also split where a pause between words exceeds 0.45 s. Whisper often merges two
/// sung lines into one segment: [`resplit_periodic`] fixes that after alignment.
pub fn lines_from_whisper(segments: &[Segment]) -> Vec<Vec<String>> {
    let mut lines = Vec::new();
    for seg in segments {
        for part in seg.words.chunk_by(|a, b| b.start - a.end <= 0.45) {
            lines.push(part.iter().map(|w| w.text.clone()).collect());
        }
    }
    lines
}

/// The sung lines of a lyrics file, as words.
pub fn lines_from_file(path: &Path) -> Result<Vec<Vec<String>>> {
    let text = std::fs::read_to_string(path).with_context(|| path.display().to_string())?;
    Ok(text
        .lines()
        .map(|l| l.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
        .filter(|l| !l.is_empty())
        .collect())
}

/// Aligned lines put on their own grid: sung lines usually start on a regular grid (every one or two bars), while Whisper's
/// segments merge lines or break them in the middle. The grid: period p = the median interval between line starts, phase
/// from the start most others agree with (refined on those). It is trusted when at least 0.6 of the starts lie within
/// 0.15 p of it; then (1) a line longer than 1.15 p is split at the words starting within 0.15 p of each grid start inside
/// it, and (2) a line starting off the grid in the same grid slot as the previous line is merged into it. Lines keep at
/// least two words. Without a trusted grid the lines come back unchanged.
pub fn resplit_periodic(lines: Vec<Line>) -> Vec<Line> {
    const LONG: f64 = 1.15;
    const SNAP: f64 = 0.15;
    const SHARE: f64 = 0.6;
    let lines: Vec<Line> = lines.into_iter().filter(|l| !l.words.is_empty()).collect();
    let starts: Vec<f64> = lines.iter().map(|l| l.words[0].start).collect();
    if starts.len() < 3 {
        return lines;
    }
    let p = median(&starts.windows(2).map(|w| w[1] - w[0]).collect::<Vec<_>>());
    if p <= 0.0 {
        return lines;
    }
    // How far a start lies from the grid through g, in periods.
    let off = |t: f64, g: f64| {
        let r = (t - g) / p;
        r - rint(r)
    };
    let near = |t: f64, g: f64| off(t, g).abs() * p <= SNAP * p;
    let count = |g: f64| starts.iter().filter(|t| near(**t, g)).count();
    let mut g0 = starts[0];
    for &g in &starts[1..] {
        if count(g) > count(g0) {
            g0 = g;
        }
    }
    let on: Vec<f64> = starts.iter().copied().filter(|t| near(*t, g0)).collect();
    if (on.len() as f64 / starts.len() as f64) < SHARE {
        return lines;
    }
    g0 += median(&on.iter().map(|t| off(*t, g0) * p).collect::<Vec<_>>());
    // A start a little before its grid line belongs to it.
    let slot = |t: f64| ((t - g0) / p + SNAP).floor() as i64;

    let mut pieces: Vec<Vec<Word>> = Vec::new();
    for ln in lines {
        let ws = ln.words;
        if ws[ws.len() - 1].voiced_end - ws[0].start <= LONG * p {
            pieces.push(ws);
            continue;
        }
        let mut cuts = vec![0];
        for k in slot(ws[0].start) + 1..=slot(ws[ws.len() - 1].start) {
            let want = g0 + k as f64 * p;
            let gap = |j: usize| (ws[j].start - want).abs();
            let Some(j) = (1..ws.len()).reduce(|a, b| if gap(b) < gap(a) { b } else { a }) else { break };
            if gap(j) <= SNAP * p && j >= cuts[cuts.len() - 1] + 2 && ws.len() - j >= 2 {
                cuts.push(j);
            }
        }
        cuts.push(ws.len());
        pieces.extend(cuts.windows(2).map(|c| ws[c[0]..c[1]].to_vec()));
    }
    let mut merged: Vec<Vec<Word>> = Vec::new();
    for ws in pieces {
        let s = ws[0].start;
        match merged.last_mut() {
            Some(last) if !near(s, g0) && slot(s) == slot(last[0].start) => last.extend(ws),
            _ => merged.push(ws),
        }
    }
    merged.into_iter().map(Line::of).collect()
}

/// Where the forced alignment put each letter of each word: (start, end) in s, in the word's order; a word with none of the
/// aligner's letters has none.
pub type Letters = Vec<Vec<(f64, f64)>>;

/// What [`word_timeline`] did, numbers only.
#[derive(Clone, Debug, Default)]
struct Counts {
    snapped: usize,
    phrase: usize,
    attack: usize,
    unaligned: usize,
}

/// The vocal's level and voicing, hop by hop, and the words' rules read off them.
struct Voice<'a> {
    rel: &'a [f64],
    voiced: &'a [bool],
    onsets: &'a [(f64, f64)],
}

impl Voice<'_> {
    fn at(&self, t: f64) -> bool {
        self.voiced[(rint(t / HOP).max(0.0) as usize).min(self.voiced.len() - 1)]
    }

    fn gap(&self, i: usize) -> bool {
        !self.voiced[i] || self.rel[i] < -30.0
    }

    fn sung(&self, i: usize) -> bool {
        self.voiced[i] && self.rel[i] > -25.0
    }

    /// The first sung sound after a breath just before the letter the aligner put at `s`.
    fn phrase_onset(&self, s: f64, prev: f64) -> Option<f64> {
        let hop_at = |t: f64| (t / HOP) as i64;
        let end = hop_at(s + 0.05).min(self.voiced.len() as i64 - 6);
        let from = hop_at(s - 0.6).max(hop_at(prev + 0.05)).max(1);
        let (mut best, mut run) = (None, 0);
        for i in from..end {
            let i = i as usize;
            if self.gap(i) {
                run += 1;
                continue;
            }
            if run >= 12 && (i..i + 6).filter(|&k| self.sung(k)).count() >= 4 {
                best = Some(i as f64 * HOP);
            }
            run = 0;
        }
        best.filter(|b| s - 0.45 <= *b && *b <= s + 0.05)
    }

    /// Where the sound a word's first letter sits in began: the last vocal onset from `lo` to the CTC start at which the
    /// voice comes up out of a dip (8 dB over its quietest of the 0.09 s before: a second flux peak a tenth of a second
    /// into a held sound has no dip of its own) and then holds until that letter. CTC places a letter where it is surest of
    /// it, and on a soft attack or a held vowel that is well into the sound: a line that opens on a vowel came out 0.13 to
    /// 0.33 s late, past what the snap reaches, with no breath long or clean enough for `phrase_onset` (one voiced hop in
    /// the breath, or an attack that rises through -30 dB over a few hops, resets its run). The word began where the sound
    /// did.
    fn attack(&self, s: f64, lo: f64) -> Option<f64> {
        let (rel, m) = (self.rel, self.voiced.len());
        let top = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let low = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
        let letter = (rint(s / HOP).max(0.0) as usize).min(m);
        let mut best = None;
        for &(t, _) in self.onsets.iter().filter(|(t, _)| lo <= *t && *t <= s + 0.05) {
            let i = rint(t / HOP) as usize;
            let after = &rel[(i + 3).min(m - 1)..(i + 11).min(m)];
            let before = &rel[i.saturating_sub(9)..i.saturating_sub(2).max(1)];
            if top(after) < -25.0 || top(after) - low(before) < 8.0 {
                continue;
            }
            let from = (i + 5).min(m);
            if from < letter && low(&rel[from..letter]) < top(after) - 12.0 {
                continue;
            }
            best = Some(t);
        }
        best
    }
}

/// The words of `lines` placed on the vocal stem `voc` (times in s of `voc`), and what was done, in numbers. `align` puts
/// the letters of the words between two times ([`Letters`]).
pub fn word_timeline(
    voc: &[f32],
    sr: f64,
    lines: &[Vec<String>],
    clip_end: f64,
    whisper: &[Segment],
    align: impl FnOnce(&[&str], f64, f64) -> Result<Letters>,
) -> Result<(Vec<Line>, Value)> {
    let rel = S::under_peak(S::rms_db(voc, sr, HOP));
    let voiced = S::voicing(&S::periodicity(voc, sr), &rel);
    let onsets = S::vocal_onsets(voc, sr);
    let voice = Voice { rel: &rel[..voiced.len()], voiced: &voiced, onsets: &onsets };
    let t_first = voiced.windows(10).position(|w| w.iter().all(|v| *v)).unwrap_or(0) as f64 * HOP;
    let words: Vec<&str> = lines.iter().flatten().map(String::as_str).collect();
    let n = words.len();

    let mut heard_as: Vec<Option<[f64; 2]>> = vec![None; n];
    let heard: Vec<&Token> = whisper.iter().flat_map(|s| &s.words).collect();
    if !heard.is_empty() {
        let a: Vec<String> = heard.iter().map(|w| letters(&w.text)).collect();
        let b: Vec<String> = words.iter().map(|w| letters(w)).collect();
        for m in matching_blocks(&a, &b) {
            for k in 0..m.size {
                heard_as[m.b + k] = Some([heard[m.a + k].start, heard[m.a + k].end]);
            }
        }
    }
    // The alignment window ends shortly after the last of these words as Whisper heard it: vocals after the chosen lines
    // (the next phrase, a chorus) would otherwise absorb the last word.
    let last = (n.saturating_sub(3)..n).rev().find_map(|i| heard_as[i].map(|h| (i, h[1])));
    let t_end = last.map_or(clip_end, |(i, end)| clip_end.min(end + 0.8 + (n - 1 - i) as f64 * 0.6));
    let placed = align(&words, t_first - 0.15, t_end)?;

    let mut count = Counts::default();
    let mut out: Vec<Word> = Vec::with_capacity(n);
    let (mut prev, mut prev_e) = (-1.0f64, -1.0f64);
    for (wi, w) in words.iter().enumerate() {
        let (s_ctc, e) = match (placed[wi].first(), placed[wi].last()) {
            (Some(a), Some(b)) => (a.0, b.1),
            _ => {
                count.unaligned += 1;
                let t = (prev + 0.05).max(0.0);
                (t, t)
            }
        };
        let mut snap: Option<(f64, f64)> = None;
        for &(t, z) in onsets.iter().filter(|(t, _)| s_ctc - 0.15 <= *t && *t <= s_ctc + 0.10) {
            let z = z * (-((t - s_ctc) / 0.08).powi(2)).exp();
            if snap.is_none_or(|b| z > b.1) {
                snap = Some((t, z));
            }
        }
        count.snapped += snap.is_some() as usize;
        let mut s = snap.map_or(s_ctc, |b| b.0);
        if let Some(t) = voice.phrase_onset(s_ctc, prev) {
            s = t;
            count.phrase += 1;
        }
        if let Some(t) = voice.attack(s_ctc, (prev + 0.05).max(prev_e - 0.03).max(s_ctc - 0.6)).filter(|t| *t < s - 0.02) {
            s = t;
            count.attack += 1;
        }
        s = s.max(prev + 0.04);
        (prev, prev_e) = (s, e);
        out.push(Word {
            text: w.to_string(),
            start: py_round(s, 3),
            end: py_round(e.max(s), 3),
            voiced_end: 0.0,
            ctc_start: Some(py_round(s_ctc, 3)),
            whisper: heard_as[wi].map(|h| h.map(|t| py_round(t, 3))),
        });
    }
    // The sung sound lasts while the vocal stays voiced.
    for k in 0..n {
        let next = out.get(k + 1).map_or(clip_end, |w| w.start);
        let w = &mut out[k];
        let (mut t, mut gap, mut last) = (w.start.max(w.end - 0.05), 0.0, w.start);
        while t < next - HOP && gap <= 0.04 {
            if voice.at(t) {
                (last, gap) = (t, 0.0);
            } else {
                gap += HOP;
            }
            t += HOP;
        }
        w.voiced_end = py_round((last + HOP).max(w.start + 0.05).min(next), 3);
        w.end = w.voiced_end;
    }
    let late: Vec<f64> = out.iter().filter_map(|w| w.whisper.map(|h| h[0] - w.start)).collect();
    let stats = json!({
        "snapped": count.snapped, "phrase": count.phrase, "attack": count.attack, "unaligned": count.unaligned,
        "whisper_minus_final_ms_median": (!late.is_empty()).then(|| rint(median(&late) * 1000.0) as i64),
        "t_first_voice": py_round(t_first, 3),
    });
    let mut words = out.into_iter();
    Ok((lines.iter().map(|l| Line::of(words.by_ref().take(l.len()).collect())).collect(), stats))
}
