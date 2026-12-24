//! VMD (MMD motion) files: reader and motion analysis (tempo, beat phase, the fit to a song's beats, energy, travel).
//!
//! Layout (little endian): 30-byte signature, 20-byte model name (cp932), then sections, each a u32 count followed by
//! records: bone keys (15-byte name, u32 frame, 3 f32 position, 4 f32 quaternion xyzw, 64 bytes interpolation), morph keys
//! (15-byte name, u32 frame, f32 weight), camera keys (u32 frame, f32 distance, 3 f32 position, 3 f32 rotation, 24 bytes
//! interpolation, u32 view angle, u8 orthographic), then light, self-shadow and IK sections. MMD units: 1 unit = 8 cm; y is
//! up; 30 frames per second.
//!
//! The reader and the beat a motion is laid on are grade A; the energies within 1e-9 of the Python.

use anyhow::{Result, bail};
use mk_base::cp932::{text, two_byte};
use mk_base::np::{self, Mode};
use rayon::prelude::*;
use serde::Serialize;
use std::path::Path;

pub const MMD_FPS: f64 = 30.0;
pub const MMD_UNIT_M: f64 = 0.08;
const LIMBS: [&str; 7] = ["腕", "ひじ", "手首", "頭", "首", "足", "ひざ"];

/// A bone's keys in order of time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BoneTrack {
    pub frames: Vec<i64>,
    pub pos: Vec<[f32; 3]>,
    /// x, y, z, w
    pub quat: Vec<[f32; 4]>,
    /// The easing into each key from the one before, 0..127: of x, y, z and the turn, each its curve's two control points
    /// (x1, y1, x2, y2).
    pub ease: Vec<[[u8; 4]; 4]>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MorphTrack {
    pub frames: Vec<i64>,
    pub weights: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraKey {
    pub frame: i64,
    pub distance: f64,
    pub position: [f64; 3],
    pub rotation: [f64; 3],
    pub fov: f64,
    pub ortho: bool,
}

/// A motion: its tracks by name, in the order the file first names them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Motion {
    pub model: String,
    pub bones: Vec<(String, BoneTrack)>,
    pub morphs: Vec<(String, MorphTrack)>,
    pub camera: Vec<CameraKey>,
}

/// Little-endian values out of the file.
struct Bytes<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        match self.data.get(self.at..self.at + n) {
            Some(b) => {
                self.at += n;
                Ok(b)
            }
            None => bail!("the file ends inside a key"),
        }
    }

    /// A section's count; 0 where the file has ended.
    fn count(&mut self) -> usize {
        self.take(4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as usize)
    }
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_bits(u32_at(b, i))
}

/// The records of a section by the name each starts with, in the order the names first come.
fn by_name<'a>(b: &mut Bytes<'a>, size: usize) -> Result<Vec<(&'a [u8], Vec<&'a [u8]>)>> {
    let mut out: Vec<(&[u8], Vec<&[u8]>)> = Vec::new();
    let mut place = std::collections::HashMap::new();
    for _ in 0..b.count() {
        let rec = b.take(size)?;
        let key = rec[..15].split(|b| *b == 0).next().unwrap_or(&[]);
        let i = *place.entry(key).or_insert_with(|| {
            out.push((key, Vec::new()));
            out.len() - 1
        });
        out[i].1.push(&rec[15..]);
    }
    Ok(out)
}

fn is_vmd(data: &[u8]) -> bool {
    data.starts_with(b"Vocaloid Motion Data")
}

pub fn read(path: &Path) -> Result<Motion> {
    let data = mk_base::reads::read(path)?;
    if !is_vmd(&data) {
        bail!("{}: not a VMD file", path.display());
    }
    parse(&data)
}

/// The motion in a file's bytes.
pub fn parse(data: &[u8]) -> Result<Motion> {
    if !is_vmd(data) {
        bail!("not a VMD file");
    }
    let mut b = Bytes { data, at: 30 };
    let mut out = Motion { model: text(b.take(20)?), ..Default::default() };
    for (key, mut recs) in by_name(&mut b, 111)? {
        recs.sort_by_key(|r| u32_at(r, 0));
        let track = BoneTrack {
            frames: recs.iter().map(|r| u32_at(r, 0) as i64).collect(),
            pos: recs.iter().map(|r| [4, 8, 12].map(|i| f32_at(r, i))).collect(),
            quat: recs.iter().map(|r| [16, 20, 24, 28].map(|i| f32_at(r, i))).collect(),
            ease: recs.iter().map(|r| [32, 48, 64, 80].map(|i| [r[i], r[i + 4], r[i + 8], r[i + 12]])).collect(),
        };
        out.bones.push((text(key), track));
    }
    for (key, mut recs) in by_name(&mut b, 23)? {
        recs.sort_by(|a, b| u32_at(a, 0).cmp(&u32_at(b, 0)).then(f32_at(a, 4).total_cmp(&f32_at(b, 4))));
        let track = MorphTrack {
            frames: recs.iter().map(|r| u32_at(r, 0) as i64).collect(),
            weights: recs.iter().map(|r| f32_at(r, 4)).collect(),
        };
        out.morphs.push((text(key), track));
    }
    for _ in 0..b.count() {
        let r = b.take(61)?;
        let three = |i: usize| [0, 4, 8].map(|k| f32_at(r, i + k) as f64);
        out.camera.push(CameraKey {
            frame: u32_at(r, 0) as i64,
            distance: f32_at(r, 4) as f64,
            position: three(8),
            rotation: three(20),
            fov: u32_at(r, 56) as f64,
            ortho: r[60] != 0,
        });
    }
    let key = |k: &CameraKey| (k.distance, k.position, k.rotation, k.fov, k.ortho);
    out.camera.sort_by(|a, b| {
        let rest = key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal);
        a.frame.cmp(&b.frame).then(rest)
    });
    Ok(out)
}

/// The bytes of a VMD mirrored left for right, as MMD mirrors a motion: every bone key's name with 左 and 右 traded (the other
/// side's bone, the same length in cp932), its position's x negated and its rotation reflected through the body's middle
/// plane, (x, y, z, w) -> (x, -y, -z, w) (VMD rotations are in the world's axes, so a twist bone's turn about its own axis
/// becomes the same turn about the other side's). The facial keys and the sections after them are kept as they are.
pub fn mirror(data: &[u8]) -> Result<Vec<u8>> {
    // 左 and 右 in cp932
    const LEFT: [u8; 2] = [0x8d, 0xb6];
    const RIGHT: [u8; 2] = [0x89, 0x45];
    if !is_vmd(data) {
        bail!("not a VMD file");
    }
    let n = Bytes { data, at: 50 }.count();
    let mut out = data.to_vec();
    if data.len() < 54 + n * 111 {
        bail!("the file ends inside a key");
    }
    for rec in out[54..54 + n * 111].chunks_exact_mut(111) {
        let end = rec[..15].iter().position(|b| *b == 0).unwrap_or(15);
        let mut i = 0;
        // a character cut off by the field's end, or none of cp932: the name is kept
        let mut sides = Vec::new();
        let whole = loop {
            match rec[i..end] {
                [] => break true,
                [a, b, ..] if matches!(a, 0x81..=0x9f | 0xe0..=0xfc) => {
                    if two_byte(a, b).is_none() {
                        break false;
                    }
                    if [a, b] == LEFT || [a, b] == RIGHT {
                        sides.push(i);
                    }
                    i += 2;
                }
                [a] if matches!(a, 0x81..=0x9f | 0xe0..=0xfc) => break false,
                _ => i += 1,
            }
        };
        for i in sides.into_iter().filter(|_| whole) {
            let other = if rec[i..i + 2] == LEFT { RIGHT } else { LEFT };
            rec[i..i + 2].copy_from_slice(&other);
        }
        // the sign bits of x, qy and qz
        for at in [19, 35, 39] {
            rec[at + 3] ^= 0x80;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------- analysis
/// `v`'s channel over the frames 0..nf, linear between keys.
fn channel<const K: usize>(frames: &[f64], v: &[[f32; K]], k: usize, nf: usize) -> Vec<f64> {
    let ys: Vec<f64> = v.iter().map(|v| v[k] as f64).collect();
    let mut j = 0;
    let last = frames.len() - 1;
    (0..nf)
        .map(|f| {
            let x = f as f64;
            while j < last && frames[j + 1] <= x {
                j += 1;
            }
            if x < frames[0] {
                ys[0]
            } else if j == last {
                ys[last]
            } else {
                (ys[j + 1] - ys[j]) / (frames[j + 1] - frames[j]) * (x - frames[j]) + ys[j]
            }
        })
        .collect()
}

impl BoneTrack {
    fn times(&self) -> Vec<f64> {
        self.frames.iter().map(|f| *f as f64).collect()
    }

    /// The angle (rad) the bone turns by from each frame to the next, linear quaternion interpolation between keys.
    pub fn angular_speed(&self, nf: usize) -> Vec<f64> {
        let t = self.times();
        let q: [Vec<f64>; 4] = std::array::from_fn(|k| channel(&t, &self.quat, k, nf));
        let unit = |i: usize| {
            let q = [q[0][i], q[1][i], q[2][i], q[3][i]];
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt() + 1e-9;
            q.map(|x| x / n)
        };
        let mut before = unit(0);
        let mut out = vec![0.0; nf];
        for (i, o) in out.iter_mut().enumerate().skip(1) {
            let q = unit(i);
            let d = (q[0] * before[0] + q[1] * before[1]) + q[2] * before[2] + q[3] * before[3];
            *o = 2.0 * d.abs().clamp(0.0, 1.0).acos();
            before = q;
        }
        out
    }
}

/// How clear a beat a motion has.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tempo {
    pub period_frames: f64,
    pub phase_frame: f64,
    pub score: f64,
    /// the best score over the median score: above about 1.4 a clear beat
    pub contrast: f64,
}

/// How a motion plays on a song's beats.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Fit {
    #[serde(skip)]
    pub scale: f64,
    /// the strip's first frame, in scene frames from clip 0
    #[serde(skip)]
    pub start: f64,
    pub motion_bpm: f64,
    pub song_bpm: f64,
    #[serde(rename = "scale")]
    pub scale_shown: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_beat: Option<f64>,
}

/// How far the centre bone wanders.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Travel {
    pub xy_extent_m: f64,
    pub path_m: f64,
    pub bounce_std_m: f64,
    pub in_place: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct TempoReport {
    pub bpm: f64,
    pub period_frames: f64,
    pub phase_frame: f64,
    pub score: f64,
    pub contrast: f64,
    pub clear: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Energy {
    pub mean_rad_per_frame: f64,
    pub p90_rad_per_frame: f64,
}

/// What a motion file holds.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Summary {
    pub model: String,
    pub frames: usize,
    pub duration_s: f64,
    pub bone_tracks: usize,
    pub bone_keys: usize,
    pub morph_tracks: usize,
    pub morph_keys: usize,
    pub camera_keys: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Analysis {
    #[serde(flatten)]
    pub summary: Summary,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tempo: Option<TempoReport>,
    pub energy: Option<Energy>,
    pub travel: Travel,
    pub bones_used: Vec<String>,
    pub morphs_used: Vec<String>,
}

fn sorted(names: impl Iterator<Item = String>) -> Vec<String> {
    let mut v: Vec<String> = names.collect();
    v.sort_unstable();
    v
}

impl Motion {
    pub fn bone(&self, name: &str) -> Option<&BoneTrack> {
        self.bones.iter().find(|b| b.0 == name).map(|b| &b.1)
    }

    pub fn n_frames(&self) -> usize {
        let bones = self.bones.iter().filter_map(|b| b.1.frames.last());
        let morphs = self.morphs.iter().filter_map(|m| m.1.frames.last());
        let last = bones.chain(morphs).chain(self.camera.last().map(|c| &c.frame)).max();
        last.map_or(0, |l| *l as usize) + 1
    }

    pub fn duration(&self) -> f64 {
        self.n_frames() as f64 / MMD_FPS
    }

    pub fn summary(&self) -> Summary {
        Summary {
            model: self.model.clone(),
            frames: self.n_frames(),
            duration_s: np::py_round(self.duration(), 3),
            bone_tracks: self.bones.len(),
            bone_keys: self.bones.iter().map(|b| b.1.frames.len()).sum(),
            morph_tracks: self.morphs.len(),
            morph_keys: self.morphs.iter().map(|m| m.1.frames.len()).sum(),
            camera_keys: self.camera.len(),
        }
    }

    /// Onset envelope: centre-bone landings (upward acceleration) + limb angular acceleration; and limb energy.
    pub fn envelope(&self) -> (Vec<f64>, Vec<f64>) {
        let nf = self.n_frames();
        let mut env = vec![0.0; nf];
        let rising = |v: &[f64]| -> Vec<f64> { gradient(v).into_iter().map(|x| x.max(0.0)).collect() };
        let most = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max) + 1e-9;
        for b in ["センター", "グルーブ"] {
            if let Some(t) = self.bone(b).filter(|t| t.frames.len() > 4) {
                let acc = rising(&gradient(&channel(&t.times(), &t.pos, 1, nf)));
                let top = most(&acc);
                env.iter_mut().zip(&acc).for_each(|(e, a)| *e += a / top);
            }
        }
        let limbs: Vec<&BoneTrack> = self
            .bones
            .iter()
            .filter(|(name, t)| t.frames.len() > 8 && LIMBS.iter().any(|l| name.contains(l)))
            .map(|b| &b.1)
            .collect();
        let speeds: Vec<Vec<f64>> = limbs.par_iter().map(|t| t.angular_speed(nf)).collect();
        let mut energy = vec![0.0; nf];
        for s in speeds {
            energy.iter_mut().zip(s).for_each(|(e, s)| *e += s);
        }
        let ea = rising(&np::convolve(&energy, &[1.0 / 3.0; 3], Mode::Same));
        let top = most(&ea);
        env.iter_mut().zip(&ea).for_each(|(e, a)| *e += 0.5 * a / top);
        (env, energy)
    }

    /// The comb-filter tempo over `lo..=hi` bpm (70..180), every quarter of a beat a minute. `None`: a motion too short or
    /// flat (camera only, motionless).
    pub fn tempo_phase(&self, lo: f64, hi: f64) -> Option<Tempo> {
        tempo_of(&self.envelope().0, lo, hi)
    }

    /// How to play the motion so that its beats land on a song's (`beats`, clip seconds; `fps` the scene's frame rate). The
    /// motion's beat is `bpm` when given (the tempo of the song it was made for: [`Motion::tempo_phase`] searches 70-180 bpm
    /// and can settle on half or twice the beat, or on a pattern of the moves that is not the beat at all), else the one
    /// found; its phase is the one found at that period. `per_beat` motion beats play to each song beat (2: on the 8ths,
    /// 0.5: one every other beat): the strip's scale stretches them over the song's median beat. The first motion beat at or
    /// after source frame `src_from` lands on the song's beats (each cut into round(per_beat) parts when that is 2 or more)
    /// nearest to where it would fall with `src_from` played at clip second `start_t`.
    pub fn beat_fit(
        &self,
        beats: &[f64],
        fps: f64,
        start_t: f64,
        src_from: f64,
        bpm: Option<f64>,
        per_beat: f64,
    ) -> Result<Fit> {
        let (lo, hi) = bpm.map_or((70.0, 180.0), |b| (b, b));
        let Some(tp) = self.tempo_phase(lo, hi) else { bail!("no beat in the motion") };
        if beats.len() < 2 {
            bail!("no beats in the timeline");
        }
        let period = tp.period_frames;
        let gaps: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
        let song_s = np::median(&gaps);
        let scale = song_s * fps / per_beat / period;
        let n = np::rint(per_beat).max(1.0) as usize;
        let mut grid: Vec<f64> = Vec::with_capacity(gaps.len() * n + 1);
        for (b, gap) in beats.iter().zip(&gaps) {
            grid.extend((0..n).map(|k| if n == 1 { *b } else { b + gap * (k as f64 / n as f64) }));
        }
        grid.push(beats[beats.len() - 1]);
        // the first motion beat at or after `from`, and where it would land unsnapped (frames from clip 0)
        let src_beat = tp.phase_frame + ((src_from - tp.phase_frame) / period).ceil() * period;
        let want = start_t * fps + (src_beat - src_from) * scale;
        let near = |g: &f64| (g * fps - want).abs();
        let land = grid.iter().fold(grid[0], |b, g| if near(g) < near(&b) { *g } else { b }) * fps;
        Ok(Fit {
            scale,
            start: land - (src_beat - src_from) * scale,
            motion_bpm: np::py_round(MMD_FPS * 60.0 / period, 2),
            song_bpm: np::py_round(60.0 / song_s, 2),
            scale_shown: np::py_round(scale, 4),
            per_beat: (per_beat != 1.0).then_some(per_beat),
        })
    }

    /// How far the centre bone wanders: its extent over the floor, its path's length and its vertical bounce.
    pub fn travel(&self) -> Travel {
        let Some(t) = self.bone("センター").filter(|t| t.frames.len() >= 2) else {
            return Travel { xy_extent_m: 0.0, path_m: 0.0, bounce_std_m: 0.0, in_place: true };
        };
        let (times, nf) = (t.times(), self.n_frames());
        let [x, y, z] = [0, 1, 2].map(|k| {
            let mut v = channel(&times, &t.pos, k, nf);
            v.iter_mut().for_each(|v| *v *= MMD_UNIT_M);
            v
        });
        let spread = |v: &[f64]| {
            let (lo, hi) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(*v), h.max(*v)));
            hi - lo
        };
        let extent = spread(&x).max(spread(&z));
        let steps: Vec<f64> = (1..nf)
            .map(|i| {
                let (dx, dz) = (x[i] - x[i - 1], z[i] - z[i - 1]);
                (dx * dx + dz * dz).sqrt()
            })
            .collect();
        Travel {
            xy_extent_m: np::py_round(extent, 3),
            path_m: np::py_round(np::sum(&steps), 3),
            bounce_std_m: np::py_round(np::std(&y), 4),
            in_place: extent < 0.6,
        }
    }

    pub fn analyse(&self) -> Analysis {
        let (env, energy) = self.envelope();
        let tempo = tempo_of(&env, 70.0, 180.0).map(|t| TempoReport {
            bpm: np::py_round(MMD_FPS * 60.0 / t.period_frames, 2),
            period_frames: np::py_round(t.period_frames, 3),
            phase_frame: np::py_round(t.phase_frame, 2),
            score: np::py_round(t.score, 4),
            contrast: np::py_round(t.contrast, 3),
            clear: t.contrast > 1.4,
        });
        Analysis {
            summary: self.summary(),
            tempo,
            energy: (!energy.is_empty()).then(|| Energy {
                mean_rad_per_frame: np::py_round(np::mean(&energy), 4),
                p90_rad_per_frame: np::py_round(np::percentile(&energy, 90.0), 4),
            }),
            travel: self.travel(),
            bones_used: sorted(self.bones.iter().map(|b| b.0.clone())),
            morphs_used: sorted(self.morphs.iter().map(|m| m.0.clone())),
        }
    }
}

/// `numpy.gradient(v)`, and nothing of a single value.
fn gradient(v: &[f64]) -> Vec<f64> {
    if v.len() < 2 { vec![0.0; v.len()] } else { np::gradient(v, 1.0) }
}

fn tempo_of(env: &[f64], lo: f64, hi: f64) -> Option<Tempo> {
    if env.len() < 40 {
        return None;
    }
    let edge = (env.len() / 10).min(100);
    let (a, b) = (edge as f64, (env.len() - edge) as f64);
    let tries = np::arange(lo, hi + 1e-9, 0.25);
    // each tempo's best phase: score, phase
    let tops: Vec<(f64, f64)> = tries
        .par_iter()
        .map(|bpm| {
            let period = MMD_FPS * 60.0 / bpm;
            let mut top = (0.0, 0.0);
            let mut hits = Vec::new();
            for ph in np::arange(0.0, period, 0.5) {
                hits.clear();
                hits.extend(np::arange(a + ph, b, period).into_iter().map(|x| env[np::rint(x) as usize]));
                if hits.len() >= 4 {
                    let s = np::mean(&hits);
                    if s > top.0 {
                        top = (s, ph);
                    }
                }
            }
            top
        })
        .collect();
    let mut best: Option<usize> = None;
    for (i, t) in tops.iter().enumerate() {
        if t.0 > best.map_or(0.0, |b| tops[b].0) {
            best = Some(i);
        }
    }
    let i = best?; // a flat envelope has none
    let period_frames = MMD_FPS * 60.0 / tries[i];
    let scores: Vec<f64> = tops.iter().map(|t| t.0).collect();
    Some(Tempo {
        period_frames,
        phase_frame: np::py_mod(a + tops[i].1, period_frames),
        score: tops[i].0,
        contrast: tops[i].0 / (np::median(&scores) + 1e-9),
    })
}
