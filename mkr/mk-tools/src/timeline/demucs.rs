//! A mix separated into drums, bass, other and vocals: Demucs' hybrid transformer (htdemucs, its published weights). Grade B:
//! the stems of the original to 60 dB and better.
//!
//! The network hears 7.8 s at a time, twice: as sound and as its spectrum. Each goes down four layers of convolutions, the
//! two meet in a transformer, and each comes back up; the stems are the sum of both. Stretches overlap by a quarter and are
//! blended with a triangle.

use std::f64::consts::PI;
use std::sync::mpsc;

use anyhow::Result;
use rayon::prelude::*;
use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

use super::signal::Stereo;
use crate::nn::weights::{Weight, Weights, hugging_face};
use crate::nn::{self, Engine, Fun, Graph, Layers, Slide, View};

/// Samples the network hears at once: 7.8 s.
const LEN: usize = 343_980;
/// From one stretch to the next.
const STRIDE: usize = LEN / 4 * 3;
/// Samples of a spectrum's window.
const FFT: usize = 4096;
const HOP: usize = FFT / 4;
/// Spectra of a stretch.
const FRAMES: usize = LEN.div_ceil(HOP);
/// Frequencies the network hears of each (all but the highest).
const FREQS: usize = FFT / 2;
/// Samples the first spectrum starts before the stretch.
const LEAD: usize = HOP / 2 * 3;
/// Every layer takes windows of 8 and moves by 4.
const KERNEL: usize = 8;
const STEP: usize = 4;
const LAYERS: usize = 4;
const HEADS: usize = 8;

/// Residual branches over time: [b, t, 1, c].
fn dconv(l: &mut Layers, name: &str, x: &View) -> Result<View> {
    let mut x = x.clone();
    for d in 0..2 {
        let name = |k: usize| format!("{name}.dconv.layers.{d}.{k}");
        let far = 1 << d;
        let w = l.weight(&format!("{}.weight", name(0)))?.permute(&[0, 2, 1]).unsqueeze(2);
        let b = l.bias(&name(0))?;
        let how = Slide { dilation: [far, 1], pad: [(far, far), (0, 0)], ..Slide::default() };
        let y = l.g.conv(&x, &w, b.as_ref(), how, 1);
        let y = l.norm(&name(1), &y, 3)?;
        let y = l.g.map(Fun::Gelu, &[&y]);
        let y = one_by_one(l, &name(3), &y)?;
        let y = l.norm(&name(4), &y, 3)?;
        let y = l.g.glu(&y);
        let scale = l.weight(&format!("{}.scale", name(6)))?;
        x = l.g.map(Fun::MulAdd, &[&y, &scale, &x]);
    }
    Ok(x)
}

/// A convolution over one value: a linear layer.
fn one_by_one(l: &mut Layers, name: &str, x: &View) -> Result<View> {
    let w = l.w.get(&format!("{name}.weight"))?;
    let shape = w.shape[..2].to_vec();
    let w = l.g.constant(w.reshaped(shape));
    let b = l.bias(name)?;
    Ok(l.g.linear(x, &w, b.as_ref()))
}

/// Weights of a convolution along one axis, [out, in, window(, 1)], as [out, window, 1, in].
fn along(l: &mut Layers, name: &str) -> Result<View> {
    let w = l.w.get(&format!("{name}.weight"))?;
    let shape = w.shape[..3].to_vec();
    Ok(l.g.constant(w.reshaped(shape)).permute(&[0, 2, 1]).unsqueeze(2))
}

/// One layer down: [a, along, 1, c]; `turn` gives the residual branches time as their axis.
fn encode(l: &mut Layers, name: &str, x: &View, turn: bool) -> Result<View> {
    let w = along(l, &format!("{name}.conv"))?;
    let b = l.bias(&format!("{name}.conv"))?;
    let pad = KERNEL / 4;
    let more = x.shape[1].next_multiple_of(STEP) - x.shape[1];
    let how = Slide { stride: [STEP, 1], pad: [(pad, pad + more), (0, 0)], ..Slide::default() };
    let y = l.g.conv(x, &w, b.as_ref(), how, 1);
    let y = l.g.map(Fun::Gelu, &[&y]);
    let y = if turn {
        dconv(l, name, &y.permute(&[1, 0, 2, 3]))?.permute(&[1, 0, 2, 3])
    } else {
        dconv(l, name, &y)?
    };
    let y = one_by_one(l, &format!("{name}.rewrite"), &y)?;
    Ok(l.g.glu(&y))
}

/// One layer up, to `len` values along the axis.
fn decode(l: &mut Layers, name: &str, x: &View, skip: &View, len: usize, turn: bool, last: bool) -> Result<View> {
    let x = l.g.add(x, skip);
    let rewrite = format!("{name}.rewrite");
    let b = l.bias(&rewrite)?;
    let y = if turn {
        // Over three frequencies and three moments: [1, frequency, time, c].
        let w = l.weight(&format!("{rewrite}.weight"))?.permute(&[0, 2, 3, 1]);
        let how = Slide { pad: [(1, 1), (1, 1)], ..Slide::default() };
        let y = l.g.conv(&x.permute(&[2, 1, 0, 3]), &w, b.as_ref(), how, 1);
        let y = l.g.glu(&y);
        dconv(l, name, &y.permute(&[1, 2, 0, 3]))?.permute(&[1, 0, 2, 3])
    } else {
        let w = along(l, &rewrite)?;
        let how = Slide { pad: [(1, 1), (0, 0)], ..Slide::default() };
        let y = l.g.conv(&x, &w, b.as_ref(), how, 1);
        let y = l.g.glu(&y);
        dconv(l, name, &y)?
    };
    let up = format!("{name}.conv_tr");
    let w = l.w.get(&format!("{up}.weight"))?;
    let shape = w.shape[..3].to_vec();
    let w = l.g.constant(w.reshaped(shape)).permute(&[0, 2, 1]);
    let b = l.bias(&up)?;
    let y = l.g.conv_transpose(&y, &w, b.as_ref(), STEP).cut(1, KERNEL / 4, len);
    Ok(if last { y } else { l.g.map(Fun::Gelu, &[&y]) })
}

/// One layer of the transformer: `x` [t, c] looks at itself, or at `other`.
fn transform(l: &mut Layers, name: &str, x: &View, other: Option<&View>) -> Result<View> {
    let q = l.norm(&format!("{name}.norm1"), x, 1)?;
    let (kv, att, last) = match other {
        Some(o) => (l.norm(&format!("{name}.norm2"), o, 1)?, "cross_attn", "norm3"),
        None => (q.clone(), "self_attn", "norm2"),
    };
    // One matrix holds the queries', keys' and values' layers.
    let c = x.shape[1];
    let (w, b) = (l.weight(&format!("{name}.{att}.in_proj_weight"))?, l.weight(&format!("{name}.{att}.in_proj_bias"))?);
    let [q, k, v] = [(0, &q), (1, &kv), (2, &kv)].map(|(i, x)| l.g.linear(x, &w.cut(0, i * c, c), Some(&b.cut(0, i * c, c))));
    let y = l.g.attention(&q, &k, &v, HEADS, None);
    let y = l.linear(&format!("{name}.{att}.out_proj"), &y)?;
    let scale = l.weight(&format!("{name}.gamma_1.scale"))?;
    let x = l.g.map(Fun::MulAdd, &[&y, &scale, x]);
    let y = l.norm(&format!("{name}.{last}"), &x, 1)?;
    let y = l.linear(&format!("{name}.linear1"), &y)?;
    let y = l.g.map(Fun::Gelu, &[&y]);
    let y = l.linear(&format!("{name}.linear2"), &y)?;
    let scale = l.weight(&format!("{name}.gamma_2.scale"))?;
    let x = l.g.map(Fun::MulAdd, &[&y, &scale, &x]);
    l.norm(&format!("{name}.norm_out"), &x, 2)
}

/// Sines that tell one moment from another: [t, c].
fn moments(t: usize, c: usize) -> Weight {
    let half = c / 2;
    let mut v = vec![0f32; t * c];
    for (i, row) in v.chunks_exact_mut(c).enumerate() {
        for k in 0..half {
            let phase = i as f64 / 10000f64.powf(k as f64 / (half - 1) as f64);
            row[k] = phase.cos() as f32;
            row[half + k] = phase.sin() as f32;
        }
    }
    Weight::own(vec![t, c], v)
}

/// Sines that tell one moment and frequency from another: [t * f, c], the first half of a row for the moment.
fn moments_and_frequencies(t: usize, f: usize, c: usize) -> Weight {
    let half = c / 2;
    let mut v = vec![0f32; t * f * c];
    for (i, row) in v.chunks_exact_mut(c).enumerate() {
        for (from, at) in [(0, i / f), (half, i % f)] {
            for k in 0..half / 2 {
                let phase = at as f64 * (-(10000f64.ln()) * (2 * k) as f64 / half as f64).exp();
                row[from + 2 * k] = phase.sin() as f32;
                row[from + 2 * k + 1] = phase.cos() as f32;
            }
        }
    }
    Weight::own(vec![t * f, c], v)
}

/// The network: a stretch's spectra [frames, frequencies, 1, 4] (each side's real and imaginary parts) and its sound
/// [1, samples, 1, 2], both at mean 0 and deviation 1, to the four stems' of each.
fn describe(w: &Weights) -> Result<Graph> {
    let mut l = Layers { g: Graph::default(), w };
    let mut x = l.g.input(&[FRAMES, FREQS, 1, 4]);
    let mut xt = l.g.input(&[1, LEN, 1, 2]);
    let (mut saved, mut saved_t) = (Vec::new(), Vec::new());
    for i in 0..LAYERS {
        let (len, len_t) = (x.shape[1], xt.shape[1]);
        xt = encode(&mut l, &format!("tencoder.{i}"), &xt, false)?;
        x = encode(&mut l, &format!("encoder.{i}"), &x, true)?;
        if i == 0 {
            // What tells one frequency from another: ten times the stored values, a fifth of it added.
            let e = l.weight("freq_emb.embedding.weight")?.unsqueeze(1);
            let two = l.g.number(2.0);
            x = l.g.map(Fun::MulAdd, &[&e, &two, &x]);
        }
        saved.push((x.clone(), len));
        saved_t.push((xt.clone(), len_t));
    }

    let (t, f, c, tt) = (x.shape[0], x.shape[1], x.shape[3], xt.shape[1]);
    let rows = l.g.reshape(&x, &[t * f, c]);
    let rows_t = l.g.reshape(&xt, &[tt, c]);
    let mut y = one_by_one(&mut l, "channel_upsampler", &rows)?;
    let mut yt = one_by_one(&mut l, "channel_upsampler_t", &rows_t)?;
    let wide = y.shape[1];
    y = l.norm("crosstransformer.norm_in", &y, 1)?;
    yt = l.norm("crosstransformer.norm_in_t", &yt, 1)?;
    let (e, et) = (l.g.constant(moments_and_frequencies(t, f, wide)), l.g.constant(moments(tt, wide)));
    (y, yt) = (l.g.add(&y, &e), l.g.add(&yt, &et));
    for i in 0.. {
        let (name, name_t) = (format!("crosstransformer.layers.{i}"), format!("crosstransformer.layers_t.{i}"));
        if !w.has(&format!("{name}.norm1.weight")) {
            break;
        }
        // Each branch looks at itself, then at the other, in turn.
        let cross = i % 2 == 1;
        let next = transform(&mut l, &name, &y, cross.then_some(&yt))?;
        yt = transform(&mut l, &name_t, &yt, cross.then_some(&y))?;
        y = next;
    }
    let y = one_by_one(&mut l, "channel_downsampler", &y)?;
    let yt = one_by_one(&mut l, "channel_downsampler_t", &yt)?;
    x = l.g.reshape(&y, &[t, f, 1, c]);
    xt = l.g.reshape(&yt, &[1, tt, 1, c]);

    for i in 0..LAYERS {
        let last = i == LAYERS - 1;
        let (skip, len) = saved.pop().expect("a layer up for each down");
        x = decode(&mut l, &format!("decoder.{i}"), &x, &skip, len, true, last)?;
        let (skip, len) = saved_t.pop().expect("a layer up for each down");
        xt = decode(&mut l, &format!("tdecoder.{i}"), &xt, &skip, len, false, last)?;
    }
    l.g.output(&x);
    l.g.output(&xt);
    Ok(l.g)
}

/// `x` moved to mean 0 and scaled to deviation 1, and what brings it back.
fn level(x: &mut [f32]) -> (f32, f32) {
    let n = x.len() as f64;
    let mean = x.par_iter().map(|v| *v as f64).sum::<f64>() / n;
    let dev = (x.par_iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let by = (1.0 / (1e-5 + dev)) as f32;
    x.par_iter_mut().for_each(|v| *v = (*v - mean as f32) * by);
    (mean as f32, dev as f32)
}

/// The window of a spectrum: Hann's, its period the window.
fn window() -> Vec<f32> {
    (0..FFT).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / FFT as f64).cos()) as f32).collect()
}

/// A stretch as the network hears it.
struct Heard {
    at: usize,
    spectra: Vec<f32>,
    sound: Vec<f32>,
    /// Mean and deviation of each.
    levels: [(f32, f32); 2],
}

/// The samples of a stretch from `at` on; around a stretch that runs past the song's end its middle stays the middle, with
/// what the song has before it.
fn cut(mix: &Stereo, at: usize, len: usize) -> Stereo {
    let from = at as isize - ((LEN - len) / 2) as isize;
    let n = mix[0].len() as isize;
    let side = |x: &Vec<f32>| {
        let mut out = vec![0f32; LEN];
        let (a, b) = (from.max(0), (from + LEN as isize).min(n));
        out[(a - from) as usize..(b - from) as usize].copy_from_slice(&x[a as usize..b as usize]);
        out
    };
    [side(&mix[0]), side(&mix[1])]
}

fn hear(part: &Stereo, at: usize, window: &[f32]) -> Heard {
    let plan = RealFftPlanner::<f32>::new().plan_fft_forward(FFT);
    let scale = 1.0 / (FFT as f32).sqrt();
    let mut spectra = vec![0f32; FRAMES * FREQS * 4];
    spectra.par_chunks_exact_mut(FREQS * 4).enumerate().for_each_init(
        || (plan.make_input_vec(), plan.make_output_vec(), plan.make_scratch_vec()),
        |(time, freq, scratch), (f, out)| {
            for (side, x) in part.iter().enumerate() {
                for (i, (t, w)) in time.iter_mut().zip(window).enumerate() {
                    // Mirrored at both ends.
                    let p = (f * HOP + i) as isize - LEAD as isize;
                    let p = if p < 0 { -p } else if p >= LEN as isize { 2 * LEN as isize - 2 - p } else { p };
                    *t = x[p as usize] * w;
                }
                plan.process_with_scratch(time, freq, scratch).expect("the buffers are the plan's own");
                for (o, c) in out.chunks_exact_mut(4).zip(freq.iter()) {
                    o[side * 2] = c.re * scale;
                    o[side * 2 + 1] = c.im * scale;
                }
            }
        },
    );
    let mut sound: Vec<f32> = part[0].iter().zip(&part[1]).flat_map(|(a, b)| [*a, *b]).collect();
    let levels = [level(&mut spectra), level(&mut sound)];
    Heard { at, spectra, sound, levels }
}

/// The network's answer as the sound of eight channels: each stem's left and right.
fn sound_of(spectra: &[f32], sound: &[f32], levels: [(f32, f32); 2], window: &[f32]) -> Vec<Vec<f32>> {
    let plan = RealFftPlanner::<f32>::new().plan_fft_inverse(FFT);
    // The windows' squares sum to 1.5 everywhere; the transform back leaves a factor of FFT, the scale its root.
    let scale = 1.0 / (FFT as f32).sqrt() / 1.5;
    let [(mean, dev), (mean_t, dev_t)] = levels;
    (0..8)
        .into_par_iter()
        .map(|ch| {
            let mut out: Vec<f32> = sound.iter().skip(ch).step_by(8).map(|v| v * dev_t + mean_t).collect();
            let (mut freq, mut time) = (plan.make_input_vec(), plan.make_output_vec());
            let mut scratch = plan.make_scratch_vec();
            for (f, row) in spectra.chunks_exact(FREQS * 16).enumerate() {
                for (c, v) in freq.iter_mut().zip(row.chunks_exact(16)) {
                    *c = Complex::new(v[ch * 2] * dev + mean, v[ch * 2 + 1] * dev + mean);
                }
                freq[0].im = 0.0;
                freq[FREQS] = Complex::ZERO;
                plan.process_with_scratch(&mut freq, &mut time, &mut scratch).expect("both ends are real");
                let from = (f * HOP) as isize - LEAD as isize;
                let skip = (-from).max(0) as usize;
                let at = from.max(0) as usize;
                for ((o, t), w) in out[at..].iter_mut().zip(&time[skip..]).zip(&window[skip..]) {
                    *o += t * w * scale;
                }
            }
            out
        })
        .collect()
}

/// The four stems of a mix, in [`super::stems::Stems::NAMES`]' order.
pub fn separate(mix: &Stereo) -> Result<[Stereo; 4]> {
    nn::with_engine(false, |e| separate_on(e, mix))
}

pub fn separate_on(engine: &mut dyn Engine, mix: &Stereo) -> Result<[Stereo; 4]> {
    let w = Weights::safetensors(&hugging_face("adefossez/HTDemucs", "955717e8.safetensors")?)?;
    let net = engine.load(describe(&w)?)?;
    let n = mix[0].len();
    let window = &window();
    let blend = |i: usize| (i + 1).min(LEN - i) as f32 / (LEN / 2) as f32;
    let mut out: Vec<Vec<f32>> = vec![vec![0.0; n]; 8];
    let mut share = vec![0f32; n];
    // Hearing, the network and the sound of its answer each take their turn on their own thread.
    std::thread::scope(|s| -> Result<()> {
        let (to_net, heard) = mpsc::sync_channel::<Heard>(1);
        let (to_sound, answers) = mpsc::sync_channel::<(Heard, Vec<Vec<f32>>)>(1);
        s.spawn(move || {
            for at in (0..n).step_by(STRIDE) {
                let len = LEN.min(n - at);
                if to_net.send(hear(&cut(mix, at, len), at, window)).is_err() {
                    return;
                }
            }
        });
        let (out, share) = (&mut out, &mut share);
        s.spawn(move || {
            for (heard, answer) in answers {
                let channels = sound_of(&answer[0], &answer[1], heard.levels, window);
                let len = LEN.min(n - heard.at);
                let skip = (LEN - len) / 2;
                out.par_iter_mut().zip(channels).for_each(|(out, ch)| {
                    for (i, (o, v)) in out[heard.at..heard.at + len].iter_mut().zip(&ch[skip..]).enumerate() {
                        *o += v * blend(i);
                    }
                });
                share[heard.at..heard.at + len].iter_mut().enumerate().for_each(|(i, s)| *s += blend(i));
            }
        });
        for h in heard {
            let answer = engine.run(net, 0, &[&h.spectra, &h.sound])?;
            if to_sound.send((h, answer)).is_err() {
                break;
            }
        }
        Ok(())
    })?;
    out.par_iter_mut().for_each(|x| x.iter_mut().zip(&share).for_each(|(v, s)| *v /= s));
    let mut out = out.into_iter();
    Ok(std::array::from_fn(|_| std::array::from_fn(|_| out.next().expect("eight channels"))))
}
