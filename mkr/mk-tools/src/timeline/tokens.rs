//! Word onsets from Whisper's tokens (grade B against `tokens`): the fallback when CTC forced alignment
//! of a known lyric picks the wrong place, e.g. an earlier occurrence of a repeated line (docs/design.md: Timeline,
//! `--align tokens`).
//!
//! 1. [`match_words`]: Whisper's tokens against the known words, a semi-global alignment on text similarity: tokens before
//!    the first and after the last word cost nothing, so the occurrence of the lines that Whisper heard in full wins.
//! 2. [`candidates`]: the moments a word may start: the vocal's syllable onsets where it is sung, and every place the voice
//!    starts again after a stop.
//! 3. [`place`]: one candidate per word by a monotone dynamic programme: near its token's start and the previous token's end
//!    (Whisper's ends sit on the next sung onset; its starts drift, most at a phrase start), strong onsets preferred, at
//!    least 0.12 s apart, and no word of a line after a pause of 0.35 s or more since the one before. A word no token was
//!    matched to falls where the onsets and its neighbours put it.
//!
//! [`word_lines`] runs the three on a vocal stem and returns lines as `words::word_timeline` does. Never prints a word.

use anyhow::{Result, bail};
use mk_base::np::{median, py_round, rint, searchsorted};
use serde_json::{Value, json};

use super::difflib::ratio;
use super::signal::{self as S, HOP};
use super::words::{Line, Token, Word};

/// dB under the vocal's peak a sung frame reaches (a delay's echo stays below).
const SUNG_DB: f64 = -24.0;
/// Strength of "the voice starts again": a new syllable for sure.
const RESTART_Z: f64 = 5.0;
/// Strength of a Whisper word boundary that no onset backs.
const TOKEN_Z: f64 = 1.0;

/// A word's letters, digits and apostrophes, lower case.
fn norm(w: &str) -> String {
    w.to_lowercase().chars().filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == '\'').collect()
}

/// Per word, the token it was aligned to and how alike the two are. `sung`: the share of a token's span that is sung (a
/// token in silence scores up to 0.3 less).
pub fn match_words(tokens: &[Token], words: &[&str], sung: impl Fn(f64, f64) -> f64) -> Vec<Option<(usize, f64)>> {
    const GAP: f64 = 0.4;
    let (nt, nw) = (tokens.len(), words.len());
    let mut out = vec![None; nw];
    if nt == 0 || nw == 0 {
        return out;
    }
    let ww: Vec<String> = words.iter().map(|w| norm(w)).collect();
    let mut sim = vec![0.0; nt * nw];
    for (row, t) in sim.chunks_exact_mut(nw).zip(tokens) {
        let a = norm(&t.text);
        for (s, b) in row.iter_mut().zip(&ww) {
            *s = if a.is_empty() || b.is_empty() { 0.0 } else { ratio(&a, b) };
        }
    }
    let bonus: Vec<f64> = tokens.iter().map(|t| 0.3 * (sung(t.start, t.end) - 1.0)).collect();
    let w = nw + 1;
    let mut d = vec![0.0; (nt + 1) * w];
    // A word before any token is a gap; tokens before the first word are free.
    for j in 1..=nw {
        d[j] = -GAP * j as f64;
    }
    let hit = |d: &[f64], i: usize, j: usize| d[(i - 1) * w + j - 1] + sim[(i - 1) * nw + j - 1] - 0.5 + bonus[i - 1];
    for i in 1..=nt {
        for j in 1..=nw {
            d[i * w + j] = hit(&d, i, j).max(d[(i - 1) * w + j] - GAP).max(d[i * w + j - 1] - GAP);
        }
    }
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 + 1e-5 * b.abs();
    // Tokens after the last word are free.
    let mut i = 0;
    for k in 1..=nt {
        if d[k * w + nw] > d[i * w + nw] {
            i = k;
        }
    }
    let mut j = nw;
    while i > 0 && j > 0 {
        let v = d[i * w + j];
        if close(v, hit(&d, i, j)) {
            out[j - 1] = Some((i - 1, sim[(i - 1) * nw + j - 1]));
            (i, j) = (i - 1, j - 1);
        } else if close(v, d[(i - 1) * w + j] - GAP) {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    out
}

/// The vocal hop by hop.
pub struct Evidence {
    /// Pitched, loud enough, within [`SUNG_DB`] of the peak, and not the echo of a delay.
    pub sung: Vec<bool>,
    /// Syllable onsets: time, strength over the median.
    pub onsets: Vec<(f64, f64)>,
}

/// The stretches where `v` is `want`: first and one past the last.
fn runs(v: &[bool], want: bool) -> Vec<(usize, usize)> {
    let mut at = 0;
    v.chunk_by(|a, b| a == b)
        .map(|c| {
            at += c.len();
            (c[0], at - c.len(), at)
        })
        .filter(|r| r.0 == want)
        .map(|r| (r.1, r.2))
        .collect()
}

/// The highest of some levels (none: minus infinity).
fn top(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// `sung` without the runs that come back after a gap of at least 0.15 s on the pitch of the previous run's last second
/// (within 0.6 semitones: a held note sags as it dies, its delayed copy repeats the body) and peak at least 6 dB under it: a
/// delay repeating the last note, not a new word.
fn drop_echoes(sung: &mut [bool], rel: &[f64], midi: &[f64]) {
    let tail = rint(1.0 / HOP) as usize;
    let mut prev: Option<(usize, usize)> = None;
    for (a, b) in runs(sung, true) {
        if let Some((p, q)) = prev
            && (a - q) as f64 * HOP >= 0.15
            && (median(&midi[a..b]) - median(&midi[p.max(q.saturating_sub(tail))..q])).abs() < 0.6
            && top(&rel[a..b]) < top(&rel[p..q]) - 6.0
        {
            // The echo is not the run the next one is compared with.
            sung[a..b].fill(false);
            continue;
        }
        prev = Some((a, b));
    }
}

impl Evidence {
    /// The evidence of a mono vocal stem.
    pub fn of(voc: &[f32], sr: f64) -> Self {
        let rel = S::under_peak(S::rms_db(voc, sr, HOP));
        let peaks = S::periodicity(voc, sr);
        let voiced = S::voicing(&peaks, &rel);
        let midi: Vec<f64> = peaks.iter().map(|p| 69.0 + 12.0 * (sr / p.1 as f64 / 440.0).log2()).collect();
        let mut sung: Vec<bool> = voiced.iter().zip(&rel).map(|(v, r)| *v && *r > SUNG_DB).collect();
        drop_echoes(&mut sung, &rel, &midi);
        let (nov, med, mad, hop) = S::syllable_flux(voc, sr);
        let onsets = (6..nov.len().saturating_sub(6))
            .map(|i| (i, (nov[i] - med) / mad))
            .filter(|&(i, z)| z >= 1.4 && S::is_top(&nov, i, 6))
            .map(|(i, z)| ((i * hop) as f64 / sr, z))
            .collect();
        Evidence { sung, onsets }
    }

    fn index(&self, t: f64) -> usize {
        (rint(t / HOP).max(0.0) as usize).min(self.sung.len() - 1)
    }

    fn any_sung(&self, from: usize, n: usize) -> bool {
        self.sung[from.min(self.sung.len())..(from + n).min(self.sung.len())].iter().any(|s| *s)
    }

    pub fn sung_share(&self, a: f64, b: f64) -> f64 {
        let (i, j) = (self.index(a), self.index(b));
        let part = &self.sung[i..j.max(i + 1)];
        part.iter().filter(|s| **s).count() as f64 / part.len() as f64
    }

    /// Start and end of the stretches of at least `min_s` s that are not sung.
    fn pauses(&self, min_s: f64) -> Vec<(f64, f64)> {
        let last = self.sung.len() - 1;
        runs(&self.sung, false)
            .into_iter()
            .map(|(a, b)| (a, b.min(last)))
            .filter(|(a, b)| (b - a) as f64 * HOP >= min_s)
            .map(|(a, b)| (a as f64 * HOP, b as f64 * HOP))
            .collect()
    }

    /// End of the singing from `x` on: the last sung hop before a stretch of more than 0.12 s without one, at most `limit`.
    fn voiced_end(&self, x: f64, limit: f64) -> f64 {
        let g = rint(0.12 / HOP) as usize;
        let mut k = self.index(x);
        while k < self.sung.len() - 1 && (k as f64 * HOP) < limit && self.any_sung(k, g + 1) {
            k += 1;
        }
        (k as f64 * HOP).min(limit)
    }
}

/// A moment a word may start, and how strongly the vocal says so.
pub type Candidate = (f64, f64);

fn by_time(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1))
}

/// The onsets that are sung (within 60 ms) and every restart of the voice after 50 ms or more, from `from` to `to`.
pub fn candidates(ev: &Evidence, from: f64, to: f64) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = ev
        .onsets
        .iter()
        .filter(|(t, _)| from <= *t && *t <= to && ev.any_sung(ev.index(*t), 7))
        .map(|&(t, z)| (t, z.min(8.0)))
        .collect();
    out.extend((5..ev.sung.len()).filter(|&i| ev.sung[i] && !ev.any_sung(i - 5, 5)).map(|i| (i as f64 * HOP, RESTART_Z)));
    out.retain(|(t, _)| from <= *t && *t <= to);
    out.sort_by(by_time);
    out
}

/// One onset per word (flat, in order) from `cands`: see the module's text. Falls back to a 0.05 s grid of sung frames when
/// the candidates cannot hold the words.
pub fn place(
    lines: &[Vec<String>],
    tokens: &[Token],
    matched: &[Option<(usize, f64)>],
    cands: &[Candidate],
    ev: &Evidence,
) -> Result<Vec<f64>> {
    const MIN_GAP: f64 = 0.12;
    const PAUSE_COST: f64 = 2.0;
    // Per word: whether it opens a line.
    let opens: Vec<bool> = lines.iter().flat_map(|l| (0..l.len()).map(|i| i == 0)).collect();
    let pauses = ev.pauses(0.35);
    let pause_start: Vec<f64> = pauses.iter().map(|p| p.0).collect();

    let run = |cs: &[Candidate]| -> Option<Vec<f64>> {
        let n = cs.len();
        if n == 0 {
            return None;
        }
        // Per candidate: the end of the first pause that starts at or after it. A pause lies wholly between two candidates
        // when it ends before the later one (an onset may lead the sung frames by 60 ms).
        let pause_end: Vec<f64> =
            cs.iter().map(|c| pauses.get(searchsorted(&pause_start, c.0)).map_or(f64::INFINITY, |p| p.1)).collect();
        let reach: Vec<usize> = cs.iter().map(|c| cs.partition_point(|p| p.0 < c.0 - MIN_GAP + 1e-9)).collect();
        let cost = |k: usize, c: &Candidate| {
            let mut v = -0.04 * c.1;
            if let Some((tok, s)) = matched[k] {
                v += (if opens[k] { 0.15 } else if s >= 0.8 { 0.5 } else { 0.2 }) * (c.0 - tokens[tok].start).abs();
            }
            if !opens[k]
                && let Some((tok, s)) = matched[k - 1]
            {
                v += (if s >= 0.8 { 1.0 } else { 0.4 }) * (c.0 - tokens[tok].end).abs();
            }
            v
        };
        let mut acc: Vec<f64> = cs.iter().map(|c| cost(0, c)).collect();
        let mut back = vec![0u32; opens.len() * n];
        for k in 1..opens.len() {
            let mut now = vec![f64::INFINITY; n];
            for (j, c) in cs.iter().enumerate() {
                let mut best = (0, f64::INFINITY);
                for i in 0..reach[j] {
                    let paused = !opens[k] && pause_end[i] <= c.0 + 0.06;
                    let v = acc[i] + if paused { PAUSE_COST } else { 0.0 };
                    if v < best.1 {
                        best = (i, v);
                    }
                }
                if best.1.is_finite() {
                    now[j] = best.1 + cost(k, c);
                    back[k * n + j] = best.0 as u32;
                }
            }
            acc = now;
        }
        let mut j = (0..n).reduce(|a, b| if acc[b] < acc[a] { b } else { a })?;
        if !acc[j].is_finite() {
            return None;
        }
        let mut out = vec![0.0; opens.len()];
        for k in (0..opens.len()).rev() {
            out[k] = cs[j].0;
            j = back[k * n + j] as usize;
        }
        Some(out)
    };

    if opens.is_empty() {
        return Ok(Vec::new());
    }
    if cands.len() >= opens.len()
        && let Some(on) = run(cands)
    {
        return Ok(on);
    }
    let step = rint(0.05 / HOP) as usize;
    let mut all = cands.to_vec();
    all.extend((0..ev.sung.len()).step_by(step).filter(|&i| ev.sung[i]).map(|i| (i as f64 * HOP, 0.0)));
    all.sort_by(by_time);
    match run(&all) {
        Some(on) => Ok(on),
        None => bail!("the vocal has fewer sung moments than there are words"),
    }
}

/// The known `lines` placed on Whisper's `tokens` and the evidence, all in the same seconds, and what was done, in numbers.
pub fn word_lines(lines: &[Vec<String>], tokens: &[Token], ev: &Evidence, clip_end: f64) -> Result<(Vec<Line>, Value)> {
    let flat: Vec<&str> = lines.iter().flatten().map(String::as_str).collect();
    let matched = match_words(tokens, &flat, |a, b| ev.sung_share(a, b));
    let mut cands = candidates(ev, 0.0, clip_end);
    // Whisper's word boundaries where the voice sings: weak.
    let known = cands.len();
    for x in tokens.iter().flat_map(|t| [t.start, t.end]) {
        if (0.0..=clip_end).contains(&x)
            && ev.any_sung(ev.index(x), 7)
            && !cands[..known].iter().any(|c| (c.0 - x).abs() < 0.03)
        {
            cands.push((x, TOKEN_Z));
        }
    }
    cands.sort_by(by_time);
    let on = place(lines, tokens, &matched, &cands, ev)?;
    let mut out = Vec::with_capacity(lines.len());
    let mut k = 0;
    for ln in lines {
        let mut words = Vec::with_capacity(ln.len());
        for (wi, text) in ln.iter().enumerate() {
            let next = on.get(k + 1).copied().unwrap_or(clip_end);
            let end = py_round(if wi + 1 < ln.len() { next } else { ev.voiced_end(on[k], next) }, 3);
            words.push(Word {
                text: text.clone(),
                start: py_round(on[k], 3),
                end,
                voiced_end: end,
                ctc_start: None,
                whisper: matched[k].map(|(t, _)| [py_round(tokens[t].start, 3), py_round(tokens[t].end, 3)]),
            });
            k += 1;
        }
        out.push(Line::of(words));
    }
    let sure = |m: &(usize, f64)| m.1 >= 0.8;
    let off: Vec<f64> =
        matched.iter().zip(&on).filter_map(|(m, t)| m.filter(sure).map(|(k, _)| (t - tokens[k].start).abs())).collect();
    let found = matched.iter().flatten().count();
    let stats = json!({
        "anchored": off.len(), "fuzzy": found - off.len(), "unanchored": flat.len() - found,
        "anchor_offset_ms_median": (!off.is_empty()).then(|| rint(median(&off) * 1000.0) as i64),
        "t_first_voice": on.first().map(|t| py_round(*t, 3)),
    });
    Ok((out, stats))
}
