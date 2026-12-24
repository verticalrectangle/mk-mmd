//! Forced alignment: where in a vocal each letter of known words is sung. The letters' probabilities, 50 times a second,
//! are wav2vec2's (base, trained on 960 h of speech; its published weights); the path through them is CTC's best one.
//! Grade B against torchaudio: the same frame for every letter.
//!
//! A whole song is more than the card takes in one buffer. The convolutions see only their own window, so the sound is heard
//! in pieces that meet without a seam; the one thing they need of the whole, each channel's mean and spread, is gathered
//! first. The scores are those of the song in one go.

use std::collections::HashMap;

use anyhow::{Result, ensure};

use super::words::Letters;
use crate::nn::weights::{Weights, hugging_face};
use crate::nn::{self, Engine, Fold, Fun, Graph, Layers, Slide, View};

/// The letters by their place in the network's output; the first is CTC's blank, five are marks nobody sings.
const LABELS: [&str; 32] = [
    "", "", "", "", "|", "E", "T", "A", "O", "N", "I", "H", "S", "R", "D", "L", "U", "M", "W", "C", "F", "G", "Y", "P", "B",
    "V", "K", "'", "X", "J", "Q", "Z",
];
const BLANK: usize = 0;
const BREAK: usize = 4;
/// Outputs that are marks of the text's start, end and unknown letters: never part of a path, nor of the sum.
const MARKS: std::ops::Range<usize> = 1..4;

/// Kernel and stride of each convolution over the sound.
const HEAR: [(usize, usize); 7] = [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)];

/// Samples a frame is heard from, and from one frame to the next.
const SEEN: usize = 400;
const HOP: usize = 320;
/// Frames of a piece of the sound: 30 s.
const PIECE: usize = 1500;
/// Frames whose place in time is told at once.
const TURN: usize = 256;

/// A convolution over the sound [1, n, 1, c].
fn heard(l: &mut Layers, x: &View, i: usize) -> Result<View> {
    let name = format!("wav2vec2.feature_extractor.conv_layers.{i}.conv.weight");
    let k = l.weight(&name)?.permute(&[0, 2, 1]).unsqueeze(2);
    let (kernel, stride) = HEAR[i];
    assert_eq!(k.shape[1], kernel);
    Ok(l.g.conv(x, &k, None, Slide { stride: [stride, 1], ..Slide::default() }, 1))
}

/// Every channel's mean and variance after the first convolution, over `n` samples.
fn loudness(w: &Weights, n: usize) -> Result<Graph> {
    let mut l = Layers { g: Graph::default(), w };
    let x = l.g.input(&[1, n, 1, 1]);
    let x = heard(&mut l, &x, 0)?;
    let by_channel = l.g.reshape(&x.permute(&[0, 2, 3, 1]), &[x.shape[3], x.shape[1]]);
    let mean = l.g.reduce(Fold::Mean, &by_channel);
    let off = l.g.map(Fun::SquaredDifference, &[&by_channel, &mean]);
    let spread = l.g.reduce(Fold::Mean, &off);
    l.g.output(&mean);
    l.g.output(&spread);
    Ok(l.g)
}

/// `n` samples as frames; the first convolution's channels take a scale and a shift.
fn hear(w: &Weights, n: usize) -> Result<Graph> {
    let mut l = Layers { g: Graph::default(), w };
    let x = l.g.input(&[1, n, 1, 1]);
    let mut x = heard(&mut l, &x, 0)?;
    let c = x.shape[3];
    let [scale, shift] = [0, 1].map(|_| l.g.input(&[c]));
    x = l.g.map(Fun::MulAdd, &[&x, &scale, &shift]);
    x = l.g.map(Fun::Gelu, &[&x]);
    for i in 1..HEAR.len() {
        x = heard(&mut l, &x, i)?;
        x = l.g.map(Fun::Gelu, &[&x]);
    }
    l.g.output(&x);
    Ok(l.g)
}

/// The frames of a sound, `piece` of them at a time: one row after the other.
fn frames(engine: &mut dyn Engine, w: &Weights, v16: &[f32], piece: usize) -> Result<Vec<f32>> {
    ensure!(v16.len() >= SEEN, "the vocal is too short to align: {} samples", v16.len());
    let mut programs = HashMap::new();
    let (kernel, stride) = HEAR[0];
    let (firsts, step) = ((v16.len() - kernel) / stride + 1, piece * HOP / stride);
    let mut parts = Vec::new();
    for from in (0..firsts).step_by(step) {
        let m = step.min(firsts - from);
        let n = (m - 1) * stride + kernel;
        let id = match programs.get(&n) {
            Some(id) => *id,
            None => *programs.entry(n).insert_entry(engine.load(loudness(w, n)?)?).get(),
        };
        parts.push((m as f64, engine.run(id, 0, &[&v16[from * stride..][..n]])?));
    }
    // The whole's mean and variance from the pieces'.
    let norm = "wav2vec2.feature_extractor.conv_layers.0.layer_norm";
    let (a, b) = (w.get(&format!("{norm}.weight"))?.values(), w.get(&format!("{norm}.bias"))?.values());
    let over = |f: &dyn Fn(&[Vec<f32>]) -> f64| parts.iter().map(|(m, p)| m * f(p)).sum::<f64>() / firsts as f64;
    let (scale, shift): (Vec<f32>, Vec<f32>) = a.iter().zip(&b).enumerate().map(|(c, (a, b))| {
        let mean = over(&|p| p[0][c] as f64);
        let variance = over(&|p| p[1][c] as f64 + (p[0][c] as f64 - mean).powi(2));
        let scale = *a as f64 / (variance + 1e-5).sqrt();
        (scale as f32, (*b as f64 - mean * scale) as f32)
    }).unzip();

    let all = (v16.len() - SEEN) / HOP + 1;
    let mut out = Vec::new();
    programs.clear();
    for from in (0..all).step_by(piece) {
        let n = (piece.min(all - from) - 1) * HOP + SEEN;
        let id = match programs.get(&n) {
            Some(id) => *id,
            None => *programs.entry(n).insert_entry(engine.load(hear(w, n)?)?).get(),
        };
        out.append(&mut engine.run(id, 0, &[&v16[from * HOP..][..n], &scale, &shift])?.remove(0));
    }
    Ok(out)
}

/// The network from `t` frames of `c` values on: per frame, every label's score.
fn describe(w: &Weights, t: usize, c: usize) -> Result<Graph> {
    let mut l = Layers { g: Graph::default(), w };
    let x = l.g.input(&[t, c]);
    let x = l.norm("wav2vec2.feature_projection.layer_norm", &x, 1)?;
    let x = l.linear("wav2vec2.feature_projection.projection", &x)?;
    let x = place_in_time(&mut l, &x, TURN)?;
    let mut x = l.norm("wav2vec2.encoder.layer_norm", &x, 1)?;
    for i in 0.. {
        let name = format!("wav2vec2.encoder.layers.{i}");
        if !w.has(&format!("{name}.layer_norm.weight")) {
            break;
        }
        let q = l.linear(&format!("{name}.attention.q_proj"), &x)?;
        let k = l.linear(&format!("{name}.attention.k_proj"), &x)?;
        let v = l.linear(&format!("{name}.attention.v_proj"), &x)?;
        let y = l.g.attention(&q, &k, &v, 12, None);
        let y = l.linear(&format!("{name}.attention.out_proj"), &y)?;
        let y = l.g.add(&x, &y);
        let y = l.norm(&format!("{name}.layer_norm"), &y, 1)?;
        let z = l.linear(&format!("{name}.feed_forward.intermediate_dense"), &y)?;
        let z = l.g.map(Fun::Gelu, &[&z]);
        let z = l.linear(&format!("{name}.feed_forward.output_dense"), &z)?;
        let z = l.g.add(&y, &z);
        x = l.norm(&format!("{name}.final_layer_norm"), &z, 1)?;
    }
    let y = l.linear("lm_head", &x)?;
    l.g.output(&y);
    Ok(l.g)
}

/// `x` [t, c] plus what tells one moment from another: a grouped convolution over 128 frames, its weights stored as a
/// direction and, per place in the window, a length. `turn` frames at a time: laid out side by side, the windows of a whole
/// song are gigabytes.
fn place_in_time(l: &mut Layers, x: &View, turn: usize) -> Result<View> {
    let name = "wav2vec2.encoder.pos_conv_embed.conv";
    let (v, len) = (l.w.get(&format!("{name}.weight_v"))?, l.w.get(&format!("{name}.weight_g"))?.values());
    let [out, part, k] = v.shape[..] else { anyhow::bail!("{name}: weights {:?}", v.shape) };
    let mut values = v.values();
    for (i, len) in len.iter().enumerate() {
        let square: f64 = values.iter().skip(i).step_by(k).map(|v| *v as f64 * *v as f64).sum();
        let by = (*len as f64 / square.sqrt()) as f32;
        values.iter_mut().skip(i).step_by(k).for_each(|v| *v *= by);
    }
    let w = l.g.constant(nn::weights::Weight::own(vec![out, part, k], values)).permute(&[0, 2, 1]).unsqueeze(2);
    let bias = l.bias(name)?;
    let (t, c) = (x.shape[0], x.shape[1]);
    let x4 = l.g.reshape(x, &[1, t, 1, c]);
    // An even window has no middle: the last of the t + 1 places is let go.
    let padded = l.g.pad(&x4, &[(0, 0), (k / 2, k / 2 - 1), (0, 0), (0, 0)], 0.0);
    let y = l.g.temp(&[1, t, 1, c]);
    for from in (0..t).step_by(turn) {
        let n = turn.min(t - from);
        let one = l.g.conv(&padded.cut(1, from, n + k - 1), &w, bias.as_ref(), Slide::default(), c / part);
        l.g.map_into(Fun::Copy, false, &[&one], &y.cut(1, from, n));
    }
    let y = l.g.map(Fun::Gelu, &[&y]);
    let y = l.g.reshape(&y, &[t, c]);
    Ok(l.g.add(x, &y))
}

/// Per frame, the natural logarithm of every label's probability.
fn log_probabilities(engine: &mut dyn Engine, v16: &[f32]) -> Result<Vec<[f32; 32]>> {
    let w = Weights::safetensors(&hugging_face("facebook/wav2vec2-base-960h", "model.safetensors")?)?;
    let x = frames(engine, &w, v16, PIECE)?;
    let t = (v16.len() - SEEN) / HOP + 1;
    let id = engine.load(describe(&w, t, x.len() / t)?)?;
    let out = engine.run(id, 0, &[&x])?.remove(0);
    let mut rows = out.as_chunks::<32>().0.to_vec();
    for r in &mut rows {
        r[MARKS].fill(f32::NEG_INFINITY);
        let top = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum = r.iter().map(|v| ((v - top) as f64).exp()).sum::<f64>().ln() as f32 + top;
        r.iter_mut().for_each(|v| *v -= sum);
    }
    Ok(rows)
}

/// The best path of `labels` through the frames: for each, its first frame and one past its last. Every label takes one or
/// more frames, blanks may lie between, and must where the same label comes twice.
fn best_path(rows: &[[f32; 32]], labels: &[usize]) -> Result<Vec<(usize, usize)>> {
    let (t, l) = (rows.len(), labels.len());
    let twice = labels.windows(2).filter(|w| w[0] == w[1]).count();
    ensure!(t >= l + twice, "the vocal is too short for its words: {t} frames of 0.02 s for {l} letters");
    if l == 0 {
        return Ok(Vec::new());
    }
    // State 2i + 1 is label i, the even ones the blanks around them.
    let states = 2 * l + 1;
    let label = |s: usize| if s % 2 == 0 { BLANK } else { labels[s / 2] };
    let mut score = vec![f32::NEG_INFINITY; states];
    score[0] = rows[0][BLANK];
    score[1] = rows[0][labels[0]];
    let mut from = vec![0u8; t * states];
    for (i, row) in rows.iter().enumerate().skip(1) {
        // Downwards: the states a step comes from are still the last frame's.
        for s in (0..states).rev() {
            let stay = score[s];
            let one = if s > 0 { score[s - 1] } else { f32::NEG_INFINITY };
            let skips = s % 2 == 1 && s > 1 && labels[s / 2] != labels[s / 2 - 1];
            let two = if skips { score[s - 2] } else { f32::NEG_INFINITY };
            let (best, back) = if two > one && two > stay {
                (two, 2)
            } else if one > stay && one > two {
                (one, 1)
            } else {
                (stay, 0)
            };
            score[s] = best + row[label(s)];
            from[i * states + s] = back;
        }
    }
    let mut s = if score[states - 1] > score[states - 2] { states - 1 } else { states - 2 };
    let mut spans = vec![(usize::MAX, 0); l];
    for i in (0..t).rev() {
        if s % 2 == 1 {
            let span = &mut spans[s / 2];
            *span = (i, span.1.max(i + 1));
        }
        s -= from[i * states + s] as usize;
    }
    Ok(spans)
}

/// Where the letters of `words` are sung in a vocal at 16 kHz, looked for between `t0` and `t1` (s).
pub fn align(v16: &[f32], words: &[&str], t0: f64, t1: f64) -> Result<Letters> {
    let rows = nn::with_engine(false, |e| log_probabilities(e, v16))?;
    align_with(&rows, v16.len(), words, t0, t1)
}

fn align_with(rows: &[[f32; 32]], samples: usize, words: &[&str], t0: f64, t1: f64) -> Result<Letters> {
    let frame = samples as f64 / 16000.0 / rows.len() as f64;
    // Per label of the path: the word it belongs to, or none for the break between two.
    let (mut labels, mut owner) = (Vec::new(), Vec::new());
    for (i, w) in words.iter().enumerate() {
        if i > 0 {
            labels.push(BREAK);
            owner.push(None);
        }
        for c in w.chars() {
            let c: String = c.to_uppercase().collect();
            if let Some(at) = LABELS.iter().position(|l| *l == c && *l != "|" && !l.is_empty()) {
                labels.push(at);
                owner.push(Some(i));
            }
        }
    }
    let f0 = ((t0.max(0.0) / frame) as usize).min(rows.len());
    let f1 = ((t1 / frame).max(0.0) as usize).clamp(f0, rows.len());
    let mut out: Letters = vec![Vec::new(); words.len()];
    for ((a, b), owner) in best_path(&rows[f0..f1], &labels)?.into_iter().zip(owner) {
        if let Some(i) = owner {
            out[i].push(((a + f0) as f64 * frame, (b + f0) as f64 * frame));
        }
    }
    Ok(out)
}

/// The letters' probabilities of a vocal, for proving the network against the original.
#[doc(hidden)]
pub fn emissions(engine: &mut dyn Engine, v16: &[f32]) -> Result<Vec<[f32; 32]>> {
    log_probabilities(engine, v16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::cpu::Cpu;

    fn some(n: usize, seed: u64) -> Vec<f32> {
        let mut r = mk_base::rng::Rng::new(seed);
        (0..n).map(|_| r.random() as f32 - 0.5).collect()
    }

    /// A small network of made-up weights, as a file.
    fn made_up(c: usize) -> Weights {
        let name = |i: usize| format!("wav2vec2.feature_extractor.conv_layers.{i}");
        let place = "wav2vec2.encoder.pos_conv_embed.conv";
        let mut all: Vec<(String, Vec<usize>)> =
            HEAR.iter().enumerate().map(|(i, (k, _))| (format!("{}.conv.weight", name(i)), vec![c, if i == 0 { 1 } else { c }, *k])).collect();
        all.extend(["weight", "bias"].map(|p| (format!("{}.layer_norm.{p}", name(0)), vec![c])));
        all.extend([(format!("{place}.weight_v"), vec![c, c / 2, 16]), (format!("{place}.weight_g"), vec![1, 1, 16]), (format!("{place}.bias"), vec![c])]);
        let (mut head, mut data) = (serde_json::Map::new(), Vec::new());
        for (i, (name, shape)) in all.into_iter().enumerate() {
            let from = data.len();
            some(shape.iter().product(), i as u64).iter().for_each(|v| data.extend(v.to_le_bytes()));
            head.insert(name, serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [from, data.len()]}));
        }
        let head = serde_json::Value::Object(head).to_string();
        let path = std::env::temp_dir().join(format!("mk-align-{}.safetensors", std::process::id()));
        std::fs::write(&path, [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &data].concat()).expect("written");
        let w = Weights::safetensors(&path).expect("weights");
        std::fs::remove_file(path).ok();
        w
    }

    #[test]
    fn a_song_heard_in_pieces_is_the_song_heard_whole() {
        let w = made_up(4);
        let mut e = Cpu::new(true);
        // Silent, then loud: a piece's own mean and spread are not the song's. Its end fills no frame.
        let v16: Vec<f32> = some(SEEN + 52 * HOP + 123, 9).iter().enumerate().map(|(i, v)| if i < 9000 { v * 0.01 } else { *v + 0.2 }).collect();
        let whole = frames(&mut e, &w, &v16, 1000).expect("frames");
        assert_eq!(whole.len(), 53 * 4);
        let near = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-4 * (1.0 + b.abs()));
        for piece in [13, 26, 53] {
            assert!(near(&frames(&mut e, &w, &v16, piece).expect("frames"), &whole), "pieces of {piece}");
        }
        let mut placed = |turn: usize| {
            let mut l = Layers { g: Graph::default(), w: &w };
            let x = l.g.input(&[53, 4]);
            let y = place_in_time(&mut l, &x, turn).expect("a graph");
            l.g.output(&y);
            let id = e.load(l.g).expect("a program");
            e.run(id, 0, &[&whole]).expect("a result").remove(0)
        };
        let once = placed(53);
        assert!([7, 20, 52].iter().all(|n| near(&placed(*n), &once)));
    }
}
