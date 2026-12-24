//! What is sung, and roughly when: Whisper (its published weights, as CTranslate2 stores them, from the user's Hugging Face
//! cache). The rules around the network are faster-whisper's and CTranslate2's: 30 s windows, five beams, timestamps in
//! pairs, a new try at a higher temperature when a text repeats itself or is unlikely, and word times from where chosen
//! heads of the decoder look while they write a word.
//!
//! The words and their times are the original's at full precision; where two texts are nearly as likely, its usual 8-bit
//! arithmetic can tip it to the other. One rule is not the original's. It takes a text that repeats itself for an invented
//! one and draws others at random, anew on every run: a chorus comes out whole, in part or not at all. Here the draws
//! start from a fixed [`SEED`], and a likely text that only repeats itself is weighed against the draw that would replace
//! it by the voice ([`Fit`]).
//!
//! Beams share one memory of what was written ([`Beam`]): every step stores its five new places side by side, and a mask
//! says which of all of them a beam came by. Nothing is ever moved when beams part and die.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use flate2::Compression;
use flate2::write::ZlibEncoder;
use mk_base::np;
use mk_base::rng::Rng;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use serde_json::Value;

use super::signal::rms_db;
use super::words::{Segment, Token, letters};
use crate::nn::weights::{Weights, hugging_face};
use crate::nn::{self, Engine, Fun, Graph, Slide, View};

/// Spectra a second.
const RATE: f64 = 100.0;
/// Spectra of a window: 30 s.
const WINDOW: usize = 3000;
/// Places in the window the decoder sees.
const PLACES: usize = WINDOW / 2;
/// Seconds of a timestamp's step.
const TICK: f64 = 0.02;
const BEAMS: usize = 5;
/// Tokens written for a window at most: half the places the network knows, as CTranslate2 does. A text that goes round in
/// circles ends here.
const LONGEST: usize = 224;
/// How well a text packs that is one phrase going round, as the network writes over a fade-out: 5.5 and more where it was
/// seen, a sung chorus 2.9.
const LOOP: f64 = 4.0;
/// Where the draws of a window's later tries start.
const SEED: u64 = 0;
/// A mask's "not this one": far enough below that nothing is left of it, and a number 16 bits hold.
const NEVER: f32 = -1e4;

// ------------------------------------------------------------------------------------------------------------ text

/// What the tokens stand for.
struct Text {
    /// Per token, its bytes; none for the special ones.
    bytes: Vec<Vec<u8>>,
    eot: usize,
    /// The first timestamp, 0.00.
    times: usize,
    /// What every window's text starts with: a transcript, in the language.
    start: Vec<usize>,
    untimed: usize,
    silence: usize,
    /// Never written; and never written first.
    barred: Vec<usize>,
    barred_first: Vec<usize>,
    /// The language puts no spaces between words.
    unspaced: bool,
}

impl Text {
    fn read(tokenizer: &Path, config: &Value, language: &str) -> Result<Text> {
        let t = mk_base::pyjson::read(tokenizer)?;
        let vocab = t["model"]["vocab"].as_object().context("the tokenizer has no vocabulary")?;
        // A token's text is written with a letter for every byte: the printable ones stand for themselves.
        let mut of_letter = HashMap::new();
        let mut more = 256;
        for b in 0..=255u8 {
            let plain = matches!(b, b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff);
            let c = if plain { b as u32 } else { more };
            more += !plain as u32;
            of_letter.insert(char::from_u32(c).expect("a letter"), b);
        }
        let mut special = HashMap::new();
        for a in t["added_tokens"].as_array().into_iter().flatten() {
            if let (Some(id), Some(s)) = (a["id"].as_u64(), a["content"].as_str()) {
                special.insert(s, id as usize);
            }
        }
        let count = vocab.values().filter_map(Value::as_u64).chain(special.values().map(|v| *v as u64)).max().unwrap_or(0);
        let mut bytes = vec![Vec::new(); count as usize + 1];
        for (word, id) in vocab {
            if let Some(id) = id.as_u64().filter(|_| !special.contains_key(word.as_str())) {
                bytes[id as usize] = word.chars().filter_map(|c| of_letter.get(&c).copied()).collect();
            }
        }
        let named = |n: &str| special.get(n).copied().with_context(|| format!("the tokenizer has no {n}"));
        let list = |k: &str| -> Vec<usize> {
            config[k].as_array().into_iter().flatten().filter_map(|v| Some(v.as_u64()? as usize)).collect()
        };
        let sot = named("<|startoftranscript|>")?;
        let mut start = vec![sot];
        let task = named("<|transcribe|>")?;
        if count >= 51864 {
            start.extend([named(&format!("<|{language}|>")).with_context(|| format!("language '{language}'"))?, task]);
        }
        let silence = named("<|nospeech|>").or_else(|_| named("<|nocaptions|>"))?;
        let mut barred = list("suppress_ids");
        barred.extend([task, named("<|translate|>")?, sot, named("<|startofprev|>")?, named("<|startoflm|>")?, silence]);
        let untimed = named("<|notimestamps|>")?;
        Ok(Text {
            bytes,
            eot: named("<|endoftext|>")?,
            times: untimed + 1,
            start,
            untimed,
            silence,
            barred,
            barred_first: list("suppress_ids_begin"),
            unspaced: ["zh", "ja", "th", "lo", "my", "yue"].contains(&language),
        })
    }

    fn say(&self, tokens: &[usize]) -> String {
        let b: Vec<u8> = tokens.iter().filter(|t| **t < self.eot).flat_map(|t| self.bytes[*t].iter().copied()).collect();
        String::from_utf8_lossy(&b).into_owned()
    }

    /// Tokens in groups that are whole characters, and what each says.
    fn characters(&self, tokens: &[usize]) -> Vec<(String, Vec<usize>)> {
        const BROKEN: char = '\u{fffd}';
        let full: Vec<char> = self.say(tokens).chars().collect();
        let mut out = Vec::new();
        let mut group = Vec::new();
        let mut at = 0;
        for t in tokens {
            group.push(*t);
            let said = self.say(&group);
            // A character is broken when its bytes are not all there yet, unless the text itself is broken here.
            let whole = said.chars().position(|c| c == BROKEN).is_none_or(|i| full.get(at + i) == Some(&BROKEN));
            if whole {
                at += said.chars().count();
                out.push((said, std::mem::take(&mut group)));
            }
        }
        out
    }

    /// Tokens as words; the end mark is one of its own.
    fn words(&self, tokens: &[usize]) -> Vec<(String, Vec<usize>)> {
        let parts = self.characters(tokens);
        if self.unspaced {
            return parts;
        }
        let mut out: Vec<(String, Vec<usize>)> = Vec::new();
        for (said, group) in parts {
            let mark = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".contains(said.trim());
            match out.last_mut() {
                Some(last) if group[0] < self.eot && !said.starts_with(' ') && !mark => {
                    last.0 += &said;
                    last.1.extend(group);
                }
                _ => out.push((said, group)),
            }
        }
        out
    }
}

// --------------------------------------------------------------------------------------------------------- the ear

/// The spectra Whisper hears: [frames, bands], a hundredth of a second each, and one past the sound's end.
fn hear(v16: &[f32], bands: usize) -> Vec<f32> {
    const FFT: usize = 400;
    const HOP: usize = 160;
    let mut x = v16.to_vec();
    x.resize(x.len() + HOP, 0.0);
    let filters = filters(bands, FFT);
    let window: Vec<f32> =
        (0..FFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / FFT as f64).cos()) as f32).collect();
    let frames = x.len() / HOP;
    let plan = RealFftPlanner::<f32>::new().plan_fft_forward(FFT);
    let mut out = vec![0f32; frames * bands];
    out.par_chunks_exact_mut(bands).enumerate().for_each_init(
        || (plan.make_input_vec(), plan.make_output_vec(), plan.make_scratch_vec()),
        |(time, freq, scratch), (f, out)| {
            for (i, (t, w)) in time.iter_mut().zip(&window).enumerate() {
                *t = x[mirror((f * HOP + i) as isize - (FFT / 2) as isize, x.len())] * w;
            }
            plan.process_with_scratch(time, freq, scratch).expect("the buffers are the plan's own");
            for (o, (first, w)) in out.iter_mut().zip(&filters) {
                let sum: f32 = freq[*first..].iter().zip(w).map(|(c, w)| c.norm_sqr() * w).sum();
                *o = sum.max(1e-10).log10();
            }
        },
    );
    let top = out.par_iter().copied().reduce(|| f32::NEG_INFINITY, f32::max);
    out.par_iter_mut().for_each(|v| *v = (v.max(top - 8.0) + 4.0) / 4.0);
    out
}

/// Index `i` of `n` values mirrored at both ends.
fn mirror(i: isize, n: usize) -> usize {
    let n = n as isize;
    (if i < 0 { -i } else if i >= n { 2 * n - 2 - i } else { i }) as usize
}

/// Per band of hearing, its first frequency bin and its weights: triangles even in pitch, of even power.
fn filters(bands: usize, fft: usize) -> Vec<(usize, Vec<f32>)> {
    // Straight below 1000 Hz, by the logarithm above.
    let step = 200.0 / 3.0;
    let bend = 1000.0 / step;
    let hz: Vec<f64> = np::linspace(0.0, 45.245640471924965, bands + 2)
        .into_iter()
        .map(|m| if m >= bend { 1000.0 * (6.4f64.ln() / 27.0 * (m - bend)).exp() } else { step * m })
        .collect();
    hz.windows(3)
        .map(|h| {
            let w: Vec<f64> = (0..=fft / 2)
                .map(|k| {
                    let f = k as f64 * 16000.0 / fft as f64;
                    ((f - h[0]) / (h[1] - h[0])).min((h[2] - f) / (h[2] - h[1])).max(0.0) * 2.0 / (h[2] - h[0])
                })
                .collect();
            let first = w.iter().position(|v| *v > 0.0).unwrap_or(0);
            let end = w.iter().rposition(|v| *v > 0.0).map_or(first, |i| i + 1);
            (first, w[first..end].iter().map(|v| *v as f32).collect())
        })
        .collect()
}

// ----------------------------------------------------------------------------------------------------- the network

/// The network's weights and sizes.
struct Model {
    w: Weights,
    /// Values of a place's description.
    width: usize,
    /// Heads of the ear and of the pen.
    heads: [usize; 2],
    layers: [usize; 2],
    bands: usize,
}

/// A graph over the model's weights.
struct Net<'a> {
    g: Graph,
    m: &'a Model,
}

impl Net<'_> {
    fn weight(&mut self, name: &str) -> Result<View> {
        Ok(self.g.constant(self.m.w.get(name)?))
    }

    fn norm(&mut self, name: &str, x: &View) -> Result<View> {
        let (w, b) = (self.weight(&format!("{name}/layer_norm/gamma"))?, self.weight(&format!("{name}/layer_norm/beta"))?);
        Ok(self.g.norm(x, 1, 1e-5, &w, &b))
    }

    /// One of the `of` layers stored as one matrix under a name.
    fn linear(&mut self, name: &str, x: &View, part: usize, of: usize) -> Result<View> {
        let w = self.weight(&format!("{name}/weight"))?;
        let n = w.shape[0] / of;
        let b = self.weight(&format!("{name}/bias"))?;
        Ok(self.g.linear(x, &w.cut(0, part * n, n), Some(&b.cut(0, part * n, n))))
    }

    fn feed(&mut self, name: &str, x: &View) -> Result<View> {
        let y = self.norm(&format!("{name}/ffn"), x)?;
        let y = self.linear(&format!("{name}/ffn/linear_0"), &y, 0, 1)?;
        let y = self.g.map(Fun::Gelu, &[&y]);
        let y = self.linear(&format!("{name}/ffn/linear_1"), &y, 0, 1)?;
        Ok(self.g.add(x, &y))
    }

    /// The keys and values the pen looks up in the window, of one layer: kept by the ear.
    fn heard(&mut self, layer: usize) -> [View; 2] {
        let (heads, d) = (self.m.heads[1], self.m.width / self.m.heads[1]);
        [self.g.state(&format!("heard k{layer}"), &[heads, d, PLACES]), self.g.state(&format!("heard v{layer}"), &[heads, PLACES, d])]
    }
}

impl Model {
    fn read(folder: &Path) -> Result<Model> {
        let w = Weights::ctranslate2(&folder.join("model.bin"))?;
        let one = |n: &str| -> Result<usize> { Ok(w.get(n)?.values()[0] as usize) };
        let count = |side: &str| (0..).take_while(|i| w.has(&format!("{side}/layer_{i}/ffn/linear_0/weight"))).count();
        let conv = w.get("encoder/conv1/weight")?;
        Ok(Model {
            width: conv.shape[0],
            bands: conv.shape[1],
            heads: [one("encoder/num_heads")?, one("decoder/num_heads")?],
            layers: [count("encoder"), count("decoder")],
            w,
        })
    }

    /// The ear: a window's spectra to what the pen looks up, kept as states.
    fn ear(&self) -> Result<Graph> {
        let mut n = Net { g: Graph::default(), m: self };
        let mut x = n.g.input(&[1, WINDOW, 1, self.bands]);
        for (name, stride) in [("encoder/conv1", 1), ("encoder/conv2", 2)] {
            let w = n.weight(&format!("{name}/weight"))?.permute(&[0, 2, 1]).unsqueeze(2);
            let b = n.weight(&format!("{name}/bias"))?;
            let how = Slide { stride: [stride, 1], pad: [(1, 1), (0, 0)], ..Slide::default() };
            x = n.g.conv(&x, &w, Some(&b), how, 1);
            x = n.g.map(Fun::Gelu, &[&x]);
        }
        let x = n.g.reshape(&x, &[PLACES, self.width]);
        let place = n.weight("encoder/position_encodings/encodings")?;
        let mut x = n.g.add(&x, &place);
        for i in 0..self.layers[0] {
            let name = format!("encoder/layer_{i}");
            let att = format!("{name}/self_attention");
            let y = n.norm(&att, &x)?;
            let [q, k, v] = [0, 1, 2].map(|p| n.linear(&format!("{att}/linear_0"), &y, p, 3));
            let y = n.g.attention(&q?, &k?, &v?, self.heads[0], None);
            let y = n.linear(&format!("{att}/linear_1"), &y, 0, 1)?;
            let y = n.g.add(&x, &y);
            x = n.feed(&name, &y)?;
        }
        let x = n.norm("encoder", &x)?;
        for i in 0..self.layers[1] {
            let name = format!("decoder/layer_{i}/attention/linear_1");
            let [k, v] = [0, 1].map(|p| n.linear(&name, &x, p, 2));
            let [to_k, to_v] = n.heard(i);
            let d = self.width / self.heads[1];
            n.g.map_into(Fun::Copy, false, &[&k?.split(1, d).permute(&[1, 2, 0])], &to_k);
            n.g.map_into(Fun::Copy, false, &[&v?.split(1, d).permute(&[1, 0, 2])], &to_v);
        }
        Ok(n.g)
    }

    /// One layer of the pen: `x` looks back (through `own`, its keys and values), then into the window. `see`: give the
    /// window's shares too.
    fn write(&self, n: &mut Net, i: usize, x: &View, own: impl FnOnce(&mut Net, View, View, View) -> View, see: bool) -> Result<(View, Option<View>)> {
        let name = format!("decoder/layer_{i}");
        let att = format!("{name}/self_attention");
        let y = n.norm(&att, x)?;
        let [q, k, v] = [0, 1, 2].map(|p| n.linear(&format!("{att}/linear_0"), &y, p, 3));
        let y = own(n, q?, k?, v?);
        let y = n.linear(&format!("{att}/linear_1"), &y, 0, 1)?;
        let x = n.g.add(x, &y);
        let att = format!("{name}/attention");
        let y = n.norm(&att, &x)?;
        let q = n.linear(&format!("{att}/linear_0"), &y, 0, 1)?;
        let [k, v] = n.heard(i);
        let share = see.then(|| n.g.shares(&q, &k, None));
        let y = n.g.attend(&q, &k, &v, None);
        let y = n.linear(&format!("{att}/linear_2"), &y, 0, 1)?;
        let y = n.g.add(&x, &y);
        Ok((n.feed(&name, &y)?, share))
    }

    /// The pen, a step: `beams` tokens to every token's score as the next. What it wrote before is kept, a place a beam and
    /// step from the step's number on; `mask` [beams, room] says which places a beam came by.
    fn pen(&self, beams: usize, room: usize) -> Result<Graph> {
        let most = LONGEST * beams;
        let mut n = Net { g: Graph::default(), m: self };
        let mut x = n.g.input(&[beams, self.width]);
        let mask = n.g.input(&[beams, room]);
        let (heads, d) = (self.heads[1], self.width / self.heads[1]);
        for i in 0..self.layers[1] {
            let own = |n: &mut Net, q: View, k: View, v: View| {
                let all_k = n.g.state(&format!("wrote {beams} k{i}"), &[heads, d, most]);
                let all_v = n.g.state(&format!("wrote {beams} v{i}"), &[heads, most, d]);
                let new_k = k.split(1, d).permute(&[1, 2, 0]);
                n.g.map_into(Fun::Copy, false, &[&new_k], &all_k.cut(2, 0, beams).at_step(2, 1));
                let new_v = v.split(1, d).permute(&[1, 0, 2]);
                n.g.map_into(Fun::Copy, false, &[&new_v], &all_v.cut(1, 0, beams).at_step(1, 1));
                n.g.attend(&q, &all_k.cut(2, 0, room), &all_v.cut(1, 0, room), Some(&mask))
            };
            x = self.write(&mut n, i, &x, own, false)?.0;
        }
        let x = n.norm("decoder", &x)?;
        let words = n.weight("decoder/embeddings/weight")?;
        let y = n.g.linear(&x, &words, None);
        n.g.output(&y);
        Ok(n.g)
    }

    /// The pen going over a finished text of `len` tokens: where each of the chosen `(layer, head)` pairs looks in the
    /// window at every token, [len, places] each. Layers past the last chosen one are left out.
    fn follow(&self, len: usize, chosen: &[(usize, usize)]) -> Result<Graph> {
        let mut n = Net { g: Graph::default(), m: self };
        let mut x = n.g.input(&[len, self.width]);
        let mask = n.g.input(&[len, len]);
        let last = chosen.iter().map(|c| c.0).max().context("the model names no heads for the words' times")?;
        ensure!(last < self.layers[1], "the model has no layer {last}");
        for i in 0..=last {
            let own = |n: &mut Net, q: View, k: View, v: View| n.g.attention(&q, &k, &v, self.heads[1], Some(&mask));
            let see = chosen.iter().any(|c| c.0 == i);
            let (y, share) = self.write(&mut n, i, &x, own, see)?;
            x = y;
            for (_, head) in chosen.iter().filter(|c| c.0 == i) {
                let one = share.as_ref().expect("asked for").cut(0, *head, 1);
                n.g.output(&one);
            }
        }
        Ok(n.g)
    }

    /// Token `t` at place `at` of a text, as the pen takes it.
    fn embed(&self, t: usize, at: usize, out: &mut Vec<f32>) -> Result<()> {
        let row = |name: &str, i: usize| -> Result<Vec<f32>> {
            let w = self.w.get(name)?;
            Ok(w.read(i * self.width, &[self.width], &[1]))
        };
        let (word, place) = (row("decoder/embeddings/weight", t)?, row("decoder/position_encodings/encodings", at)?);
        out.extend(word.iter().zip(&place).map(|(a, b)| a + b));
        Ok(())
    }
}

/// The network loaded into an engine.
struct Running<'a> {
    engine: &'a mut dyn Engine,
    model: &'a Model,
    ear: usize,
    /// The pen by its beams and room, the smallest that holds a step's places is used; the follower by its length.
    pens: HashMap<(usize, usize), usize>,
    followers: HashMap<usize, usize>,
    chosen: Vec<(usize, usize)>,
}

impl Running<'_> {
    /// The scores of the next token after each of `beams` texts: `tokens` are their last ones and the places in their texts
    /// these stand at, `came` where in the shared memory what is before them lies.
    fn step(&mut self, beams: usize, step: usize, tokens: &[(usize, usize)], came: &[&[usize]]) -> Result<Vec<f32>> {
        let first = step * beams;
        let need = first + beams;
        let room = [32, 80, 192, LONGEST].map(|n| n * beams).into_iter().find(|r| *r >= need).context("the text is too long")?;
        let pen = match self.pens.get(&(beams, room)) {
            Some(p) => *p,
            None => {
                let id = self.engine.load(self.model.pen(beams, room)?)?;
                self.pens.insert((beams, room), id);
                id
            }
        };
        let mut x = Vec::with_capacity(beams * self.model.width);
        let mut mask = vec![NEVER; beams * room];
        for (b, row) in mask.chunks_exact_mut(room).enumerate() {
            let (t, at) = tokens.get(b).copied().unwrap_or(tokens[0]);
            self.model.embed(t, at, &mut x)?;
            row[first + b] = 0.0;
            for p in came.get(b).copied().unwrap_or_default() {
                row[*p] = 0.0;
            }
        }
        Ok(self.engine.run(pen, first, &[&x, &mask])?.remove(0))
    }

    /// The start of a text read by `beams` texts at once: the scores of the first token to come, and how likely the window
    /// is silent.
    fn begin(&mut self, beams: usize, text: &Text) -> Result<(Vec<f32>, f64)> {
        // Each token of the start is a row that sees the ones before.
        let start = &text.start;
        ensure!(start.len() <= beams, "a start of {} tokens", start.len());
        let rows: Vec<(usize, usize)> = start.iter().copied().zip(0..).collect();
        let places: Vec<usize> = (0..start.len()).collect();
        let came: Vec<&[usize]> = (0..start.len()).map(|i| &places[..i]).collect();
        let mut scores = self.step(beams, 0, &rows, &came)?;
        let size = scores.len() / beams;
        let first = &mut scores[..size];
        log_softmax(first);
        let silence = (first[text.silence] as f64).exp();
        let last = start.len() - 1;
        scores.copy_within(last * size..(last + 1) * size, 0);
        scores.truncate(size);
        Ok((scores, silence))
    }

    /// The scores after every text of `next` once its last token is read, at `step`; the texts note where it lies.
    fn read(&mut self, beams: usize, step: usize, start: usize, next: &mut [Beam]) -> Result<Vec<f32>> {
        let rows: Vec<(usize, usize)> =
            next.iter().map(|b| (b.tokens[b.tokens.len() - 1], start + b.tokens.len() - 1)).collect();
        let came: Vec<&[usize]> = next.iter().map(|b| &b.places[..]).collect();
        let scores = self.step(beams, step, &rows, &came)?;
        next.iter_mut().enumerate().for_each(|(b, beam)| beam.places.push(step * beams + b));
        Ok(scores)
    }
}

// ------------------------------------------------------------------------------------------------- choosing a text

/// A text being written.
#[derive(Clone)]
struct Beam {
    tokens: Vec<usize>,
    score: f64,
    /// Where in the shared memory its tokens lie.
    places: Vec<usize>,
}

/// A window's text.
struct Written {
    tokens: Vec<usize>,
    /// The mean of its tokens' log probabilities, the end counted.
    mean: f64,
    silence: f64,
}

/// `x` as log probabilities.
fn log_softmax(x: &mut [f32]) {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = x.iter().map(|v| ((v - top) as f64).exp()).sum();
    let by = top + sum.ln() as f32;
    x.iter_mut().for_each(|v| *v -= by);
}

/// The scores of a beam's next token made log probabilities, after the rules: what is never written; a timestamp first, and
/// not past 1 s; timestamps in pairs and never backwards; a timestamp when all of them together are likelier than any word.
fn by_the_rules(text: &Text, tokens: &[usize], x: &mut [f32]) {
    const NO: f32 = f32::NEG_INFINITY;
    text.barred.iter().chain([&text.untimed]).for_each(|t| x[*t] = NO);
    let begin = text.times;
    let Some(&last) = tokens.last() else {
        text.barred_first.iter().for_each(|t| x[*t] = NO);
        x[..begin].fill(NO);
        x[begin + (1.0 / TICK).round() as usize + 1..].fill(NO);
        log_softmax(x);
        return;
    };
    let pair = last >= begin && tokens.len().checked_sub(2).is_none_or(|i| tokens[i] >= begin);
    if pair {
        x[begin..].fill(NO);
    } else if last >= begin {
        x[..text.eot].fill(NO);
    }
    if let Some(&t) = tokens.iter().rev().find(|t| **t >= begin) {
        // The end of a stretch may be the start of the next, but not its own start.
        let least = if last >= begin && !pair { t } else { t + 1 };
        x[begin..least].fill(NO);
    }
    log_softmax(x);
    let word = x[..begin].iter().copied().fold(NO, f32::max);
    let times: f64 = x[begin..].iter().map(|v| (*v as f64).exp()).sum();
    if times.ln() > word as f64 {
        x[..begin].fill(NO);
        log_softmax(x);
    }
}

/// The `n` best of the values, best first.
fn best(values: impl Iterator<Item = (f64, usize, usize)>, n: usize) -> Vec<(f64, usize, usize)> {
    let mut top: Vec<(f64, usize, usize)> = Vec::with_capacity(n + 1);
    for v in values {
        if top.len() == n && v.0 <= top[n - 1].0 {
            continue;
        }
        let at = top.partition_point(|t| t.0 >= v.0);
        top.insert(at, v);
        top.truncate(n);
    }
    top
}

impl Beam {
    fn grown(&self, score: f64, token: usize) -> Beam {
        Beam { tokens: self.tokens.iter().copied().chain([token]).collect(), score, places: self.places.clone() }
    }
}

/// The likeliest of the finished texts, by the mean of their tokens, the end mark not counted.
fn likeliest(done: Vec<Beam>, text: &Text, silence: f64) -> Result<Written> {
    let mut top: Option<(f64, Beam)> = None;
    for mut b in done {
        b.tokens.pop_if(|t| *t == text.eot);
        let each = b.score / b.tokens.len().max(1) as f64;
        if top.as_ref().is_none_or(|t| each > t.0) {
            top = Some((each, b));
        }
    }
    let (_, b) = top.context("the network wrote nothing")?;
    Ok(Written { mean: b.score / (b.tokens.len() + 1) as f64, tokens: b.tokens, silence })
}

/// The text of the window the ear has heard: the best of five beams.
fn search(net: &mut Running, text: &Text) -> Result<Written> {
    let start = text.start.len();
    let (mut scores, silence) = net.begin(BEAMS, text)?;
    let size = scores.len();
    let mut beams = vec![Beam { tokens: Vec::new(), score: 0.0, places: (0..start).collect() }];
    let mut done: Vec<Beam> = Vec::new();
    for step in 1.. {
        let full = step == LONGEST;
        // Twice the beams are looked at, so that one that ends is made up for.
        let tops: Vec<Vec<(f64, usize, usize)>> = scores
            .par_chunks_exact_mut(size)
            .zip(&beams)
            .enumerate()
            .map(|(i, (x, b))| {
                by_the_rules(text, &b.tokens, x);
                best(x.iter().enumerate().map(|(t, v)| (b.score + *v as f64, i, t)), 2 * BEAMS)
            })
            .collect();
        let all = best(tops.into_iter().flatten().filter(|c| c.0.is_finite()), 2 * BEAMS);
        let mut spare = all.iter().skip(BEAMS).filter(|c| c.2 != text.eot);
        let mut next = Vec::with_capacity(BEAMS);
        for &(score, i, token) in all.iter().take(BEAMS) {
            let grown = beams[i].grown(score, token);
            if token != text.eot && !full {
                next.push(grown);
                continue;
            }
            done.push(grown);
            next.extend(spare.next().map(|&(score, i, token)| beams[i].grown(score, token)));
        }
        if full || next.is_empty() || done.len() >= BEAMS {
            break;
        }
        scores = net.read(BEAMS, step, start, &mut next)?;
        beams = next;
    }
    likeliest(done, text, silence)
}

/// Texts of the window drawn at random, one for each temperature: the best of five. All are written side by side: it takes
/// little longer than one.
fn draw(net: &mut Running, text: &Text, temperatures: &[f64], rng: &mut Rng) -> Result<Vec<Written>> {
    let start = text.start.len();
    let count = temperatures.len() * BEAMS;
    let (first, silence) = net.begin(count, text)?;
    let size = first.len();
    let mut scores = first.repeat(count);
    let mut beams = vec![Beam { tokens: Vec::new(), score: 0.0, places: (0..start).collect() }; count];
    // Whose text each is.
    let mut of: Vec<usize> = (0..count).map(|i| i / BEAMS).collect();
    let mut done: Vec<Vec<Beam>> = vec![Vec::new(); temperatures.len()];
    for step in 1.. {
        let full = step == LONGEST;
        let chance: Vec<f64> = beams.iter().map(|_| rng.random()).collect();
        let drawn: Vec<Beam> = scores
            .par_chunks_exact_mut(size)
            .zip(&beams)
            .zip(of.par_iter().zip(&chance))
            .map(|((x, b), (of, chance))| {
                by_the_rules(text, &b.tokens, x);
                // Drawn by the probabilities sharpened by the temperature, scored by the plain ones.
                let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weight = |v: f32| ((v - top) as f64 / temperatures[*of]).exp();
                let mut left = chance * x.iter().map(|v| weight(*v)).sum::<f64>();
                let token = x.iter().position(|v| {
                    left -= weight(*v);
                    left < 0.0
                });
                let token = token.or_else(|| x.iter().rposition(|v| v.is_finite())).unwrap_or(text.eot);
                b.grown(b.score + x[token] as f64, token)
            })
            .collect();
        let (mut next, mut whose) = (Vec::new(), Vec::new());
        for (b, of) in drawn.into_iter().zip(of) {
            if full || b.tokens.last() == Some(&text.eot) {
                done[of].push(b);
            } else {
                next.push(b);
                whose.push(of);
            }
        }
        if next.is_empty() {
            break;
        }
        scores = net.read(count, step, start, &mut next)?;
        (beams, of) = (next, whose);
    }
    done.into_iter().map(|d| likeliest(d, text, silence)).collect()
}

/// How much shorter a text gets when packed: one that repeats itself packs well.
fn repetition(s: &str) -> f64 {
    let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
    let packed = z.write_all(s.as_bytes()).and_then(|()| z.finish()).map_or(1, |v| v.len());
    s.len() as f64 / packed as f64
}

impl Written {
    /// Nothing is said in the window.
    fn silent(&self) -> bool {
        self.silence > 0.6 && self.mean <= -1.0
    }
}

/// Where the voice sings, every [`TICK`]: within 30 dB of its loud end (the 95th percentile of its level), and over
/// -50 dB, which what a separation leaves of the instruments is not.
fn singing(v16: &[f32]) -> Vec<bool> {
    let db = rms_db(v16, 16000.0, TICK);
    let least = (np::percentile(&db, 95.0) - 30.0).max(-50.0);
    db.into_iter().map(|v| v > least).collect()
}

/// The usual length of a word, of all their lengths: the median, 0.7 s at most.
fn usual(lengths: impl Iterator<Item = f64>) -> f64 {
    let lengths: Vec<f64> = lengths.filter(|d| *d != 0.0).collect();
    if lengths.is_empty() { 0.0 } else { np::median(&lengths).min(0.7) }
}

/// How words sit on the voice, in seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    sung: f64,
    /// Sung without a word.
    bare: f64,
    /// Words where nobody sings.
    empty: f64,
}

/// The fit of words `(start, end)` to a voice that is `sung` or not every [`TICK`]. A word stands for a breath beside it,
/// and for twice the usual word's length at most: where words were left out, the others are stretched over the gap.
fn fit(words: &[(f64, f64)], sung: &[bool]) -> Fit {
    const BREATH: f64 = 0.3;
    let tick = |t: f64| ((t / TICK).round().max(0.0) as usize).min(sung.len());
    let most = 2.0 * usual(words.iter().map(|w| w.1 - w.0));
    let mut said = vec![false; sung.len()];
    let mut empty = 0;
    for &(start, end) in words {
        let end = end.min(start + most);
        said[tick(start - BREATH)..tick(end + BREATH)].fill(true);
        let own = &sung[tick(start)..tick(end.max(start + TICK))];
        if own.iter().filter(|s| **s).count() * 4 < own.len() {
            empty += own.len();
        }
    }
    let bare = sung.iter().zip(&said).filter(|(s, w)| **s && !**w).count();
    let [sung, bare, empty] = [sung.iter().filter(|s| **s).count(), bare, empty].map(|n| n as f64 * TICK);
    Fit { sung, bare, empty }
}

/// Where a text's words lie in the window, and how much of the window it speaks for, in [`TICK`]s.
fn laid(net: &mut Running, text: &Text, w: &Written, size: usize) -> Result<(Vec<(f64, f64)>, usize)> {
    if w.silent() {
        return Ok((Vec::new(), size / 2));
    }
    let tokens: Vec<usize> = w.tokens.iter().copied().filter(|t| *t < text.eot).collect();
    let words = word_times(net, text, &tokens, size)?;
    let closed = stretches(text, &w.tokens, 0, size).2;
    let end = words.last().map_or(0, |w| (w.end / TICK).round() as usize);
    let places = words.iter().filter(|w| !letters(&w.text).is_empty()).map(|w| (w.start, w.end)).collect();
    Ok((places, if closed { size / 2 } else { end }))
}

/// The window's text; written again at higher temperatures when it repeats itself or is unlikely, and the first that does
/// not is taken, else the likeliest of those that at least do not repeat themselves. A first text that is likely, came to
/// its end and only repeats itself may be a chorus: it stays unless the draw sits better on the voice. One that packs
/// better than [`LOOP`] is no chorus.
fn write_window(net: &mut Running, text: &Text, size: usize, sung: &[bool]) -> Result<Written> {
    let repeats = |w: &Written| repetition(text.say(&w.tokens).trim()) > 2.4;
    let good = |w: &Written| if w.mean < -1.0 { w.silence > 0.6 } else { !repeats(w) };
    let mut tries = vec![search(net, text)?];
    if good(&tries[0]) {
        return Ok(tries.remove(0));
    }
    tries.extend(draw(net, text, &[0.2, 0.4, 0.6, 0.8, 1.0], &mut Rng::new(SEED))?);
    if let Some(i) = tries.iter().position(good) {
        let first = &tries[0];
        if first.mean < -1.0 || first.tokens.len() == LONGEST || repetition(text.say(&first.tokens).trim()) > LOOP {
            return Ok(tries.remove(i));
        }
        let (whole, until) = laid(net, text, first, size)?;
        let (drawn, end) = laid(net, text, &tries[i], size)?;
        // As far as both speak: what comes after is heard in the next window.
        let sung = &sung[..until.min(end).min(sung.len())];
        let [whole, drawn] = [whole, drawn].map(|w| fit(&w, sung));
        let better = drawn.bare + drawn.empty < whole.bare + whole.empty;
        return Ok(tries.remove(if better { i } else { 0 }));
    }
    let any = tries.iter().any(|w| !repeats(w));
    let fit = tries.into_iter().filter(|w| !any || !repeats(w));
    Ok(fit.reduce(|a, b| if b.mean > a.mean { b } else { a }).expect("six tries"))
}

// ----------------------------------------------------------------------------------------------------- word times

/// A stretch of a window's text between two timestamps.
struct Stretch {
    start: f64,
    end: f64,
    tokens: Vec<usize>,
    words: Vec<Heard>,
}

struct Heard {
    text: String,
    tokens: Vec<usize>,
    start: f64,
    end: f64,
}

/// A window's tokens cut at its timestamps; where the next window starts, in spectra; and whether the text ends with one
/// timestamp (nothing is said after it).
fn stretches(text: &Text, tokens: &[usize], seek: usize, size: usize) -> (Vec<Stretch>, usize, bool) {
    let begin = text.times;
    let offset = seek as f64 / RATE;
    let n = tokens.len();
    let is_time = |i: usize| tokens[i] >= begin;
    let time = |t: usize| (t as isize - begin as isize) as f64 * TICK;
    let closed = n >= 2 && !is_time(n - 2) && is_time(n - 1);
    let mut cuts: Vec<usize> = (1..n).filter(|&i| is_time(i) && is_time(i - 1)).collect();
    if cuts.is_empty() {
        let last = tokens.iter().rev().find(|t| **t >= begin).filter(|t| **t != begin);
        let long = last.map_or(size as f64 / RATE, |t| time(*t));
        let one = Stretch { start: offset, end: offset + long, tokens: tokens.to_vec(), words: Vec::new() };
        return (vec![one], seek + size, closed);
    }
    if closed {
        cuts.push(n);
    }
    let mut out = Vec::new();
    let mut from = 0;
    for &to in &cuts {
        let part = &tokens[from..to];
        let (start, end) = (offset + time(part[0]), offset + time(part[part.len() - 1]));
        out.push(Stretch { start, end, tokens: part.to_vec(), words: Vec::new() });
        from = to;
    }
    let next = if closed { size } else { (tokens[from - 1] - begin) * 2 };
    (out, seek + next, closed)
}

/// When each word of `tokens` is said: (text, tokens, start, end) in the window's seconds.
fn word_times(net: &mut Running, text: &Text, tokens: &[usize], frames: usize) -> Result<Vec<Heard>> {
    let mut words_tokens = tokens.to_vec();
    words_tokens.push(text.eot);
    let words = text.words(&words_tokens);
    if words.len() <= 1 {
        return Ok(Vec::new());
    }
    let whole: Vec<usize> = text.start.iter().copied().chain([text.untimed]).chain(words_tokens).collect();
    let looks = follow(net, &whole)?;
    let seen = (frames / 2).clamp(1, PLACES);
    let rows = tokens.len() + 1;
    let map = attention_map(&looks, whole.len(), seen, text.start.len()..text.start.len() + rows);
    let first = path(&map, rows, seen);
    let mut out = Vec::new();
    let mut at = 0;
    for (said, group) in words.into_iter().take_while(|w| w.1[0] != text.eot) {
        let end = at + group.len();
        out.push(Heard { text: said, tokens: group, start: first[at] as f64 * TICK, end: first[end] as f64 * TICK });
        at = end;
    }
    Ok(out)
}

/// Where the chosen heads look in the window at each of `tokens`: per head [length, places], the length rounded up.
fn follow(net: &mut Running, tokens: &[usize]) -> Result<Vec<Vec<f32>>> {
    let len = tokens.len().next_multiple_of(32);
    let id = match net.followers.get(&len) {
        Some(id) => *id,
        None => {
            let id = net.engine.load(net.model.follow(len, &net.chosen)?)?;
            net.followers.insert(len, id);
            id
        }
    };
    let mut x = Vec::with_capacity(len * net.model.width);
    for i in 0..len {
        net.model.embed(tokens.get(i).copied().unwrap_or(tokens[0]), i, &mut x)?;
    }
    let mask: Vec<f32> = (0..len * len).map(|i| if i % len <= i / len { 0.0 } else { NEVER }).collect();
    net.engine.run(id, 0, &[&x, &mask])
}

/// How strongly the text's `rows` look at each of the first `seen` places: every head's look levelled over the tokens and
/// smoothed over time, and the mean of all heads.
fn attention_map(looks: &[Vec<f32>], len: usize, seen: usize, rows: std::ops::Range<usize>) -> Vec<f32> {
    const HALF: isize = 3;
    let heads: Vec<Vec<f32>> = looks
        .par_iter()
        .map(|look| {
            let row = |i: usize| &look[i * PLACES..][..seen];
            let mut level = vec![(0f32, 0f32); seen];
            for (k, l) in level.iter_mut().enumerate() {
                let mean = (0..len).map(|i| row(i)[k] as f64).sum::<f64>() / len as f64;
                let var = (0..len).map(|i| (row(i)[k] as f64 - mean).powi(2)).sum::<f64>() / len as f64;
                *l = (mean as f32, 1.0 / var.sqrt() as f32);
            }
            let mut out = Vec::with_capacity(rows.len() * seen);
            for i in rows.clone() {
                let v: Vec<f32> = row(i).iter().zip(&level).map(|(v, l)| (v - l.0) * l.1).collect();
                for k in 0..seen as isize {
                    let mut w: [f32; 7] =
                        std::array::from_fn(|j| v[mirror(k + j as isize - HALF, seen).min(seen - 1)]);
                    w.sort_by(f32::total_cmp);
                    out.push(w[3]);
                }
            }
            out
        })
        .collect();
    (0..rows.len() * seen).map(|i| heads.iter().map(|h| h[i]).sum::<f32>() / heads.len() as f32).collect()
}

/// The first place of each row on the path from the first row's first place to the last one's last that sees the most.
fn path(map: &[f32], rows: usize, seen: usize) -> Vec<usize> {
    let w = seen + 1;
    let mut cost = vec![f32::INFINITY; (rows + 1) * w];
    let mut back = vec![0u8; (rows + 1) * w];
    cost[0] = 0.0;
    for j in 1..=seen {
        for i in 1..=rows {
            let (c0, c1, c2) = (cost[(i - 1) * w + j - 1], cost[(i - 1) * w + j], cost[i * w + j - 1]);
            let (c, b) = if c0 < c1 && c0 < c2 {
                (c0, 0)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            cost[i * w + j] = c - map[(i - 1) * seen + j - 1];
            back[i * w + j] = b;
        }
    }
    back[..w].fill(2);
    (0..=rows).for_each(|i| back[i * w] = 1);
    let mut first = vec![0; rows];
    let (mut i, mut j) = (rows, seen);
    while i > 0 || j > 0 {
        if i > 0 {
            first[i - 1] = j.saturating_sub(1);
        }
        match back[i * w + j] {
            0 => (i, j) = (i - 1, j - 1),
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    first
}

/// Punctuation put with the word it belongs to; the word it was is left empty.
fn join_punctuation(words: &mut [Heard]) {
    const BEFORE: &str = "\"'“¿([{-";
    const AFTER: &str = "\"'.。,，!！?？:：”)]}、";
    let mut j = words.len().saturating_sub(1);
    for i in (0..words.len().saturating_sub(1)).rev() {
        let (a, b) = words.split_at_mut(j);
        let (previous, following) = (&mut a[i], &mut b[0]);
        if previous.text.starts_with(' ') && BEFORE.contains(previous.text.trim()) {
            following.text = std::mem::take(&mut previous.text) + &following.text;
            previous.tokens.append(&mut following.tokens);
            following.tokens = std::mem::take(&mut previous.tokens);
        } else {
            j = i;
        }
    }
    let mut i = 0;
    for j in 1..words.len() {
        let (a, b) = words.split_at_mut(j);
        let (previous, following) = (&mut a[i], &mut b[0]);
        if !previous.text.ends_with(' ') && AFTER.contains(&*following.text) {
            previous.text += &std::mem::take(&mut following.text);
            previous.tokens.append(&mut following.tokens);
        } else {
            i = j;
        }
    }
}

/// The words of a window's stretches and when they are said. Words far longer than the others are cut: at the end of a
/// sentence, and after a pause since `spoken`, when the last word before ended. The stretches take their words' ends.
fn time_words(net: &mut Running, text: &Text, parts: &mut [Stretch], seek: usize, frames: usize, mut spoken: f64) -> Result<()> {
    let own = |s: &Stretch| s.tokens.iter().copied().filter(|t| *t < text.eot).collect::<Vec<_>>();
    let counts: Vec<usize> = parts.iter().map(|s| own(s).len()).collect();
    let tokens: Vec<usize> = parts.iter().flat_map(own).collect();
    let mut words = word_times(net, text, &tokens, frames)?;
    let usual = usual(words.iter().map(|w| w.end - w.start));
    let most = usual * 2.0;
    let stop = |w: &Heard| ".。!！?？".contains(&*w.text);
    for i in 1..words.len() {
        if words[i].end - words[i].start > most {
            if stop(&words[i]) {
                words[i].end = words[i].start + most;
            } else if stop(&words[i - 1]) {
                words[i].start = words[i].end - most;
            }
        }
    }
    join_punctuation(&mut words);
    let offset = seek as f64 / RATE;
    let mut words = words.into_iter().peekable();
    for (part, count) in parts.iter_mut().zip(counts) {
        let mut taken = 0;
        while taken < count
            && let Some(mut w) = words.next()
        {
            taken += w.tokens.len();
            if !w.text.is_empty() {
                w.start = np::round(offset + w.start, 2);
                w.end = np::round(offset + w.end, 2);
                part.words.push(w);
            }
        }
        let ws = &mut part.words;
        let Some(end) = ws.first().map(|w| w.end) else { continue };
        let second = ws.get(1).map(|w| (w.start, w.end));
        if end - spoken > usual * 4.0
            && (end - ws[0].start > most || second.is_some_and(|s| s.1 - ws[0].start > most * 2.0))
        {
            if let Some((start, end)) = second
                && end - start > most
            {
                let border = (end / 2.0).max(end - most);
                ws[0].end = border;
                ws[1].start = border;
            }
            ws[0].start = (ws[0].end - most).max(0.0);
        }
        if part.start < ws[0].end && part.start - 0.5 > ws[0].start {
            ws[0].start = (ws[0].end - usual).min(part.start).max(0.0);
        } else {
            part.start = ws[0].start;
        }
        let last = ws.last_mut().expect("it has a first");
        if part.end > last.start && part.end + 0.5 < last.end {
            last.end = (last.start + usual).max(part.end);
        } else {
            part.end = last.end;
        }
        spoken = part.end;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------------- the whole

/// The folder of a model given by its name, by a Hugging Face repository or as a folder.
fn folder(model: &str) -> Result<PathBuf> {
    let given = mk_base::config::expand(model);
    if given.join("model.bin").exists() {
        return Ok(given);
    }
    let repo = match model {
        m if m.contains('/') => m.to_owned(),
        "large" => "Systran/faster-whisper-large-v3".into(),
        "turbo" | "large-v3-turbo" => "mobiuslabsgmbh/faster-whisper-large-v3-turbo".into(),
        m => match m.strip_prefix("distil-") {
            Some(m) => format!("Systran/faster-distil-whisper-{m}"),
            None => format!("Systran/faster-whisper-{m}"),
        },
    };
    for file in ["config.json", "tokenizer.json"] {
        hugging_face(&repo, file)?;
    }
    Ok(hugging_face(&repo, "model.bin")?.parent().expect("a file is in a folder").to_owned())
}

/// What is heard of a vocal.
#[derive(Default)]
pub struct Hearing {
    pub segments: Vec<Segment>,
    /// Windows whose best text leaves over half of the singing without a word.
    pub bare: Vec<Bare>,
}

/// A window (seconds) with much singing and no word for it: `without` of `sung` seconds.
pub struct Bare {
    pub start: f64,
    pub end: f64,
    pub sung: f64,
    pub without: f64,
}

/// The words of a vocal at 16 kHz with their times, as Whisper `model` hears them.
pub fn transcribe(v16: &[f32], model: &str, language: &str) -> Result<Hearing> {
    nn::with_engine(true, |e| transcribe_on(e, v16, model, language))
}

pub fn transcribe_on(engine: &mut dyn Engine, v16: &[f32], model: &str, language: &str) -> Result<Hearing> {
    let folder = folder(model)?;
    let config = mk_base::pyjson::read(&folder.join("config.json"))?;
    let text = Text::read(&folder.join("tokenizer.json"), &config, language)?;
    let model = Model::read(&folder)?;
    let chosen: Vec<(usize, usize)> = config["alignment_heads"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| Some((p[0].as_u64()? as usize, p[1].as_u64()? as usize)))
        .collect();
    let spectra = hear(v16, model.bands);
    let frames = v16.len() / 160;
    let ear = engine.load(model.ear()?)?;
    let mut net = Running { engine, model: &model, ear, pens: HashMap::new(), followers: HashMap::new(), chosen };
    let sung = singing(v16);
    let mut out = Hearing::default();
    let mut spoken = 0.0;
    let mut seek = 0;
    // A window that ends at `next` with these words. Held notes leave a third of the singing without one: over half, and
    // over 4 s, is worth telling.
    let told = |bare: &mut Vec<Bare>, seek: usize, next: usize, words: &[(f64, f64)]| {
        let f = fit(words, &sung[(seek / 2).min(sung.len())..(next / 2).min(sung.len())]);
        if f.bare > 4.0 && f.bare * 2.0 > f.sung {
            bare.push(Bare { start: seek as f64 / RATE, end: next as f64 / RATE, sung: f.sung, without: f.bare });
        }
    };
    while seek < frames {
        let size = WINDOW.min(frames - seek);
        let mut window = spectra[seek * model.bands..(seek + size) * model.bands].to_vec();
        window.resize(WINDOW * model.bands, 0.0);
        net.engine.run(net.ear, 0, &[&window])?;
        let written = write_window(&mut net, &text, size, &sung[(seek / 2).min(sung.len())..])?;
        if written.silent() {
            told(&mut out.bare, seek, seek + size, &[]);
            seek += size;
            continue;
        }
        let (mut parts, mut next, closed) = stretches(&text, &written.tokens, seek, size);
        time_words(&mut net, &text, &mut parts, seek, size, spoken)?;
        let end = parts.iter().rev().find_map(|p| p.words.last().map(|w| w.end)).or(parts.last().map(|p| p.end));
        if let Some(end) = end {
            if !closed && end > seek as f64 / RATE {
                next = np::rint(end * RATE) as usize;
            }
            spoken = end;
        }
        ensure!(next > seek, "Whisper stands still at {:.2} s", seek as f64 / RATE);
        let from = seek as f64 / RATE;
        let places: Vec<(f64, f64)> = parts.iter().flat_map(|p| &p.words).map(|w| (w.start - from, w.end - from)).collect();
        told(&mut out.bare, seek, next, &places);
        seek = next;
        for p in parts {
            if p.start == p.end || text.say(&p.tokens).trim().is_empty() {
                continue;
            }
            let words: Vec<Token> = p
                .words
                .into_iter()
                .filter(|w| !letters(&w.text).is_empty())
                .map(|w| Token { text: w.text.trim().to_owned(), start: w.start, end: w.end })
                .collect();
            if !words.is_empty() {
                out.segments.push(Segment { start: p.start, end: p.end, words });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_that_leaves_lines_out_or_makes_words_up_sits_worse_on_the_voice() {
        // Sung for 20 s, then 8 s of nothing: a word every half second.
        let sung: Vec<bool> = (0..1400).map(|i| i < 1000).collect();
        let whole: Vec<(f64, f64)> = (0..40).map(|i| (i as f64 * 0.5, i as f64 * 0.5 + 0.4)).collect();
        assert_eq!(fit(&whole, &sung), Fit { sung: 20.0, bare: 0.0, empty: 0.0 });
        // The lines from 5 to 15 s are missing: the word before them is stretched over the gap.
        let mut cut: Vec<_> = whole.iter().copied().filter(|w| w.0 < 5.0 || w.0 >= 15.0).collect();
        cut[9].1 = 15.0;
        assert!((8.0..10.0).contains(&fit(&cut, &sung).bare), "{:?}", fit(&cut, &sung));
        // A line goes on where nobody sings.
        let more: Vec<_> = whole.iter().copied().chain((0..10).map(|i| (22.0 + i as f64 * 0.5, 22.4 + i as f64 * 0.5))).collect();
        let f = fit(&more, &sung);
        assert!(f.bare == 0.0 && (f.empty - 4.0).abs() < 0.3, "{f:?}");
        // Skipped as silent.
        assert_eq!(fit(&[], &sung).bare, 20.0);
    }
}
