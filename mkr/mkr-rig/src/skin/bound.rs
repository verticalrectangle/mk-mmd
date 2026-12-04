//! A skinned mesh's box on a frame without deforming every vertex: [`Skin::bound`] gives the same box (bit for bit)
//! as the least and greatest coordinates of [`Skin::deform`]'s positions, from the few runs of vertices that can hold
//! them.
//!
//! The vertices are taken in runs of at most [`RUN`], grouped by the bones that weigh them most (per Armature
//! modifier) and then by rest position (a Morton order), so that a run's box stays small. Per run and frame a box bounds its deformed vertices in exact
//! arithmetic: the rest box plus each moving shape key block's terms (an interval holding 0, so it holds every
//! partial sum too), then per Armature modifier the box through `pre`, the union of it and its image under each bone
//! the run's vertices weigh (a vertex's blend `x + s (Σ w D x / Σ w − x)`, `0 < s ≤ 1`, lies in their hull), through
//! `post`, with the box before it where a vertex is left alone. Grown by the 32-bit rounding the arithmetic can add
//! (every term of every sum bounded by the run's largest magnitude), a run whose box cannot reach past the extremes
//! found so far holds none of them: only the others are deformed, each vertex exactly as `deform` does it. A run
//! whose values are not finite, or whose blend is not convex (a modifier group's weight outside (0, 1]), is always
//! deformed. An extreme that is 0 (its sign depends on which vertex `f32::min` met first) or none at all: `None`,
//! the caller deforms the whole mesh.

use anyhow::{Result, ensure};
use glam::{Mat4, Vec3};

use super::{CONTRIB_MIN, Skin, point_f32};
use crate::math::DMat4;

/// Vertices per run, at most.
pub const RUN: usize = 64;

type Box3 = [[f64; 3]; 2];

/// A shape key block's terms in one run: per unit of the block's value, the box of `d · w` and 0.
struct Term {
    run: u32,
    lo: [f64; 3],
    hi: [f64; 3],
}

/// A shape key entry in a run: block, the vertex's place in the run, its `diff` and weight (none: `NaN`).
#[derive(Clone, Copy)]
struct Entry {
    block: u32,
    slot: u32,
    diff: Vec3,
    weight: Option<f32>,
}

/// An Armature modifier's weights in run order (`Boxer::order`): per place `off[i]..off[i + 1]` of `bones`,
/// `weights`; the group's scale per place (none: 1).
struct ModVerts {
    off: Vec<u32>,
    bones: Vec<u32>,
    weights: Vec<f32>,
    mask: Option<Vec<f32>>,
}

/// An Armature modifier's runs: per run the bones its vertices weigh (`bones[off[r]..off[r + 1]]`) and `kind`'s bits
/// ([`STILL`], [`MOVED`], [`WILD`]).
struct ModRuns {
    off: Vec<u32>,
    bones: Vec<u32>,
    kind: Vec<u8>,
}

/// A vertex the modifier's group weighs 0 (left as it is).
const STILL: u8 = 1;
/// A vertex it blends.
const MOVED: u8 = 2;
/// A blend the hull does not bound (a group weight outside (0, 1], a weight not finite).
const WILD: u8 = 4;
/// A vertex its blend leaves at or part of the way from where it is (the box before the bones' joins the hull).
const PARTIAL: u8 = 8;

/// What [`Skin::bound`] reads of a skin, made once ([`Skin::boxer`]).
pub struct Boxer {
    runs: usize,
    /// Run `r` is places `run_off[r]..run_off[r + 1]` of the vertices in run order.
    run_off: Vec<u32>,
    /// The rest positions and the modifiers' weights in run order, so a run reads its vertices in one place.
    base: Vec<Vec3>,
    mod_verts: Vec<ModVerts>,
    rest: Vec<Box3>,
    /// Per block (`Skin::blocks`' order), per run it changes.
    terms: Vec<Vec<Term>>,
    /// Per run its shape key entries in block order: `entries[entry_off[r]..entry_off[r + 1]]`.
    entry_off: Vec<u32>,
    entries: Vec<Entry>,
    mods: Vec<ModRuns>,
}

/// One thread's scratch for [`Skin::bound`].
pub struct BoxWork {
    boxes: Vec<Box3>,
    mag: Vec<f64>,
    done: Vec<bool>,
    values: Vec<f32>,
    maps: Vec<(Mat4, Mat4)>,
    mats: Vec<Vec<Mat4>>,
    co: Vec<Vec3>,
    /// The last call's inputs (bits: shape key values, world, per modifier its armature's world and pose) and box:
    /// the same inputs, the same box.
    inputs: Vec<u64>,
    next: Vec<u64>,
    last: Option<Option<([f32; 3], [f32; 3])>>,
}

fn absmax(b: &Box3) -> f64 {
    let mut m = 0.0f64;
    for a in 0..3 {
        m = m.max(b[0][a].abs()).max(b[1][a].abs());
    }
    m
}

/// The box of `m`'s image of box `b` (exact arithmetic) and the largest magnitude a term of its sums can have.
fn affine(m: &Mat4, b: &Box3) -> (Box3, f64) {
    let cols = [m.x_axis, m.y_axis, m.z_axis];
    let t = m.w_axis;
    let c = [0, 1, 2].map(|a| 0.5 * (b[0][a] + b[1][a]));
    let e = [0, 1, 2].map(|a| 0.5 * (b[1][a] - b[0][a]));
    let big = [0, 1, 2].map(|a| b[0][a].abs().max(b[1][a].abs()));
    let mut out = [[0.0; 3]; 2];
    let mut mag = 0.0f64;
    for r in 0..3 {
        let (mut cc, mut ee, mut mm) = (t[r] as f64, 0.0, (t[r] as f64).abs());
        for k in 0..3 {
            let x = cols[k][r] as f64;
            cc += x * c[k];
            ee += x.abs() * e[k];
            mm += x.abs() * big[k];
        }
        out[0][r] = cc - ee;
        out[1][r] = cc + ee;
        mag = mag.max(mm);
    }
    (out, mag)
}

fn union(a: &mut Box3, b: &Box3) {
    for k in 0..3 {
        a[0][k] = a[0][k].min(b[0][k]);
        a[1][k] = a[1][k].max(b[1][k]);
    }
}

impl Skin {
    /// The runs' rest boxes, shape key terms and weighed bones ([`Skin::bound`]).
    pub fn boxer(&self) -> Boxer {
        let nv = self.base.len();
        // the order: per modifier the bone weighing the vertex most (none: u32::MAX), then rest position
        let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
        for p in &self.base {
            for a in 0..3 {
                if p[a].is_finite() {
                    lo[a] = lo[a].min(p[a]);
                    hi[a] = hi[a].max(p[a]);
                }
            }
        }
        let cell = |p: Vec3| -> u64 {
            let mut m = 0u64;
            let q = [0, 1, 2].map(|a| {
                let span = hi[a] - lo[a];
                let t = if span > 0.0 && p[a].is_finite() { ((p[a] - lo[a]) / span).clamp(0.0, 1.0) } else { 0.0 };
                (t * 1023.0) as u64
            });
            for bit in (0..10).rev() {
                for qa in q {
                    m = (m << 1) | ((qa >> bit) & 1);
                }
            }
            m
        };
        let dominant = |v: usize| -> Vec<u32> {
            self.mods
                .iter()
                .map(|m| {
                    if m.mask.as_ref().is_some_and(|mask| mask[v] == 0.0) {
                        return u32::MAX;
                    }
                    let mut best = (u32::MAX, f32::NEG_INFINITY);
                    for i in m.offsets[v] as usize..m.offsets[v + 1] as usize {
                        if m.weights[i] > best.1 {
                            best = (m.bones[i], m.weights[i]);
                        }
                    }
                    best.0
                })
                .collect()
        };
        let mut keyed: Vec<(Vec<u32>, u64, u32)> = (0..nv).map(|v| (dominant(v), cell(self.base[v]), v as u32)).collect();
        keyed.sort_unstable();
        let mut order = Vec::with_capacity(nv);
        let mut run_off = vec![0u32];
        let mut i = 0usize;
        while i < nv {
            let mut j = i;
            while j < nv && keyed[j].0 == keyed[i].0 {
                j += 1;
            }
            // the group in runs of nearly equal size
            let n = (j - i).div_ceil(RUN);
            for k in 0..n {
                let e = i + (j - i) * (k + 1) / n;
                order.extend(keyed[order.len()..e].iter().map(|t| t.2));
                run_off.push(e as u32);
            }
            i = j;
        }
        drop(keyed);
        let runs = run_off.len() - 1;
        let mut run_of = vec![0u32; nv];
        let mut slot_of = vec![0u32; nv];
        for r in 0..runs {
            for (k, &v) in order[run_off[r] as usize..run_off[r + 1] as usize].iter().enumerate() {
                run_of[v as usize] = r as u32;
                slot_of[v as usize] = k as u32;
            }
        }
        let rest = (0..runs)
            .map(|r| {
                let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
                for &v in &order[run_off[r] as usize..run_off[r + 1] as usize] {
                    let p = self.base[v as usize];
                    for a in 0..3 {
                        b[0][a] = b[0][a].min(p[a] as f64);
                        b[1][a] = b[1][a].max(p[a] as f64);
                    }
                }
                b
            })
            .collect();
        let mut per_run: Vec<Vec<Entry>> = vec![Vec::new(); runs];
        let mut terms = Vec::with_capacity(self.blocks.len());
        // per run the block's term being made (index into `ts`, u32::MAX: none yet)
        let mut at = vec![u32::MAX; runs];
        for (j, b) in self.blocks.iter().enumerate() {
            let mut ts: Vec<Term> = Vec::new();
            for e in 0..b.verts.len() {
                let v = b.verts[e] as usize;
                let r = run_of[v] as usize;
                if at[r] == u32::MAX {
                    at[r] = ts.len() as u32;
                    ts.push(Term { run: r as u32, lo: [0.0; 3], hi: [0.0; 3] });
                }
                let t = &mut ts[at[r] as usize];
                let w = b.weight.as_ref().map_or(1.0, |w| w[e] as f64);
                for a in 0..3 {
                    let x = b.diff[e][a] as f64 * w;
                    t.lo[a] = t.lo[a].min(x);
                    t.hi[a] = t.hi[a].max(x);
                }
                per_run[r].push(Entry {
                    block: j as u32,
                    slot: slot_of[v],
                    diff: b.diff[e],
                    weight: b.weight.as_ref().map(|w| w[e]),
                });
            }
            for t in &ts {
                at[t.run as usize] = u32::MAX;
            }
            terms.push(ts);
        }
        let mut entry_off = vec![0u32];
        let mut entries = Vec::new();
        for v in per_run {
            entries.extend(v);
            entry_off.push(entries.len() as u32);
        }
        let mods = self
            .mods
            .iter()
            .map(|m| {
                let (mut off, mut bones, mut kind) = (vec![0u32], Vec::new(), Vec::with_capacity(runs));
                for r in 0..runs {
                    let mut k = 0u8;
                    let mut bs: Vec<u32> = Vec::new();
                    for &v in &order[run_off[r] as usize..run_off[r + 1] as usize] {
                        let v = v as usize;
                        let scale = m.mask.as_ref().map_or(1.0, |mask| mask[v]);
                        if scale == 0.0 {
                            k |= STILL;
                            continue;
                        }
                        k |= MOVED;
                        if !(scale > 0.0 && scale <= 1.0) {
                            k |= WILD;
                        }
                        // the weights summed as `linear` sums them: at or under CONTRIB_MIN the vertex stays where
                        // it is; with a scale under 1 it moves part of the way
                        let mut contrib = 0.0f32;
                        for i in m.offsets[v] as usize..m.offsets[v + 1] as usize {
                            if !m.weights[i].is_finite() {
                                k |= WILD;
                            }
                            contrib += m.weights[i];
                            bs.push(m.bones[i]);
                        }
                        if !(contrib > CONTRIB_MIN) || scale != 1.0 {
                            k |= PARTIAL;
                        }
                    }
                    bs.sort_unstable();
                    bs.dedup();
                    bones.extend(bs);
                    off.push(bones.len() as u32);
                    kind.push(k);
                }
                ModRuns { off, bones, kind }
            })
            .collect();
        let base = order.iter().map(|&v| self.base[v as usize]).collect();
        let mod_verts = self
            .mods
            .iter()
            .map(|m| {
                let mut mv = ModVerts {
                    off: Vec::with_capacity(nv + 1),
                    bones: Vec::new(),
                    weights: Vec::new(),
                    mask: m.mask.as_ref().map(|mask| order.iter().map(|&v| mask[v as usize]).collect()),
                };
                mv.off.push(0);
                for &v in &order {
                    let (s, e) = (m.offsets[v as usize] as usize, m.offsets[v as usize + 1] as usize);
                    mv.bones.extend_from_slice(&m.bones[s..e]);
                    mv.weights.extend_from_slice(&m.weights[s..e]);
                    mv.off.push(mv.bones.len() as u32);
                }
                mv
            })
            .collect();
        Boxer { runs, run_off, base, mod_verts, rest, terms, entry_off, entries, mods }
    }

    /// A thread's scratch for [`Skin::bound`].
    pub fn box_work(&self, bx: &Boxer) -> BoxWork {
        let bones = self.armature_bones.iter().copied().max().unwrap_or(0);
        BoxWork {
            boxes: vec![[[0.0; 3]; 2]; bx.runs],
            mag: vec![0.0; bx.runs],
            done: vec![false; bx.runs],
            values: vec![0.0; self.blocks.len()],
            maps: vec![(Mat4::IDENTITY, Mat4::IDENTITY); self.mods.len()],
            mats: self.mods.iter().map(|_| vec![Mat4::IDENTITY; bones]).collect(),
            co: vec![Vec3::ZERO; RUN],
            inputs: Vec::new(),
            next: Vec::new(),
            last: None,
        }
    }

    /// The least and greatest coordinates of the mesh [`Skin::deform`] gives with the same inputs, bit for bit;
    /// `None` where only the whole mesh gives them (an extreme 0 or none, values that are not finite).
    pub fn bound<'a>(
        &self,
        bx: &Boxer,
        key_values: &[f64],
        world: &DMat4,
        armature: impl Fn(usize) -> (DMat4, &'a [DMat4]),
        w: &mut BoxWork,
    ) -> Result<Option<([f32; 3], [f32; 3])>> {
        ensure!(
            key_values.len() == self.key_count || self.blocks.is_empty(),
            "'{}': {} shape key values, {} blocks",
            self.object,
            key_values.len(),
            self.key_count
        );
        ensure!(w.boxes.len() == bx.runs && w.values.len() == self.blocks.len(), "'{}': box work of another mesh", self.object);
        let bits = |m: &DMat4, out: &mut Vec<u64>| out.extend(m.to_cols_array().iter().map(|x| x.to_bits()));
        w.next.clear();
        w.next.extend(key_values.iter().map(|x| x.to_bits()));
        bits(world, &mut w.next);
        for m in &self.mods {
            let (arm_world, pose) = armature(m.armature);
            bits(&arm_world, &mut w.next);
            for p in pose {
                bits(p, &mut w.next);
            }
        }
        if let Some(last) = w.last
            && w.next == w.inputs
        {
            return Ok(last);
        }
        std::mem::swap(&mut w.inputs, &mut w.next);
        w.last = None;
        let world32 = world.as_mat4();
        for (i, m) in self.mods.iter().enumerate() {
            let (arm_world, pose) = armature(m.armature);
            ensure!(
                pose.len() == m.rest_inv.len(),
                "'{}': {} pose matrices for {} bones",
                self.object,
                pose.len(),
                m.rest_inv.len()
            );
            w.maps[i] = m.prepare(&world32, &arm_world, pose, &mut w.mats[i]);
            let (pre, post) = w.maps[i];
            if !pre.is_finite() || !post.is_finite() || pose.iter().any(|p| !p.is_finite()) {
                return Ok(None);
            }
        }
        let mut moving = 0usize;
        for (j, b) in self.blocks.iter().enumerate() {
            let v = key_values[b.index] as f32;
            if !v.is_finite() {
                return Ok(None);
            }
            w.values[j] = v;
            moving += (v != 0.0) as usize;
        }
        // each run's box
        for r in 0..bx.runs {
            w.boxes[r] = bx.rest[r];
            w.mag[r] = absmax(&bx.rest[r]);
        }
        for (j, ts) in bx.terms.iter().enumerate() {
            let v = w.values[j];
            if v == 0.0 {
                continue;
            }
            let v = v as f64;
            for t in ts {
                let b = &mut w.boxes[t.run as usize];
                for a in 0..3 {
                    let (p, q) = (t.lo[a] * v, t.hi[a] * v);
                    b[0][a] += p.min(q);
                    b[1][a] += p.max(q);
                }
                let m = absmax(b);
                w.mag[t.run as usize] = w.mag[t.run as usize].max(m);
            }
        }
        const EMPTY: Box3 = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
        for (i, m) in bx.mods.iter().enumerate() {
            let (pre, post) = w.maps[i];
            for r in 0..bx.runs {
                let k = m.kind[r];
                if k & WILD != 0 {
                    w.boxes[r] = [[f64::NEG_INFINITY; 3], [f64::INFINITY; 3]];
                    w.mag[r] = f64::INFINITY;
                    continue;
                }
                if k & MOVED == 0 {
                    continue;
                }
                let before = w.boxes[r];
                let (x, mut mag) = affine(&pre, &before);
                let mut y = if k & PARTIAL != 0 { x } else { EMPTY };
                for &b in &m.bones[m.off[r] as usize..m.off[r + 1] as usize] {
                    let (z, mz) = affine(&w.mats[i][b as usize], &x);
                    union(&mut y, &z);
                    mag = mag.max(mz).max(absmax(&z));
                }
                let (mut out, mo) = affine(&post, &y);
                if k & STILL != 0 {
                    union(&mut out, &before);
                }
                w.mag[r] = w.mag[r].max(mag).max(absmax(&x)).max(mo).max(absmax(&out));
                w.boxes[r] = out;
            }
        }
        // the 32-bit rounding the arithmetic can add: every operation within 2^-24 of the run's largest magnitude
        let grow = 1.2e-7 * (moving + 200) as f64;
        for r in 0..bx.runs {
            let s = w.mag[r] * grow;
            for a in 0..3 {
                w.boxes[r][0][a] -= s;
                w.boxes[r][1][a] += s;
            }
        }
        let mut ex = Extremes::default();
        w.done.fill(false);
        // first the runs that reach furthest along each axis, then every run that can reach an extreme found (at it
        // or past it: every vertex equal to an extreme is met, so that a 0's sign is known)
        for a in 0..3 {
            for side in 0..2 {
                let mut best: Option<(usize, f64)> = None;
                for r in 0..bx.runs {
                    let x = if side == 0 { w.boxes[r][0][a] } else { -w.boxes[r][1][a] };
                    if !x.is_nan() && best.is_none_or(|(_, b)| x < b) {
                        best = Some((r, x));
                    }
                }
                if let Some((r, _)) = best
                    && !w.done[r]
                {
                    self.deform_run(bx, r, w, &mut ex);
                }
            }
        }
        for r in 0..bx.runs {
            if w.done[r] {
                continue;
            }
            let b = &w.boxes[r];
            if (0..3).any(|a| !(b[0][a] > ex.lo[a] as f64) || !(b[1][a] < ex.hi[a] as f64)) {
                self.deform_run(bx, r, w, &mut ex);
            }
        }
        let out = ex.finish()?;
        w.last = Some(out);
        Ok(out)
    }

    /// Run `r`'s vertices as [`Skin::deform`] makes them, into the extremes.
    fn deform_run(&self, bx: &Boxer, r: usize, w: &mut BoxWork, ex: &mut Extremes) {
        w.done[r] = true;
        let (v0, v1) = (bx.run_off[r] as usize, bx.run_off[r + 1] as usize);
        let co = &mut w.co[..v1 - v0];
        co.copy_from_slice(&bx.base[v0..v1]);
        for en in &bx.entries[bx.entry_off[r] as usize..bx.entry_off[r + 1] as usize] {
            let value = w.values[en.block as usize];
            if value == 0.0 {
                continue;
            }
            let c = &mut co[en.slot as usize];
            match en.weight {
                None => *c += en.diff * value,
                Some(wv) => *c += en.diff * (wv * value),
            }
        }
        for (i, m) in bx.mod_verts.iter().enumerate() {
            let (pre, post) = w.maps[i];
            let mats = &w.mats[i];
            // as `linear` does it, vertex by vertex
            for (k, p) in co.iter_mut().enumerate() {
                let v = v0 + k;
                let scale = match &m.mask {
                    Some(mask) if mask[v] == 0.0 => continue,
                    Some(mask) => mask[v],
                    None => 1.0,
                };
                let x = point_f32(&pre, *p);
                let (s, e) = (m.off[v] as usize, m.off[v + 1] as usize);
                let (mut acc, mut contrib) = (Vec3::ZERO, 0.0f32);
                for j in s..e {
                    let wk = m.weights[j];
                    acc += (point_f32(&mats[m.bones[j] as usize], x) - x) * wk;
                    contrib += wk;
                }
                let y = if contrib > CONTRIB_MIN { acc * (scale / contrib) + x } else { x };
                *p = point_f32(&post, y);
            }
        }
        for c in co.iter() {
            ex.add(c.to_array());
        }
    }
}

/// The least and greatest coordinates met, and per axis which zeros were met (bit 1: +0, bit 2: −0).
struct Extremes {
    lo: [f32; 3],
    hi: [f32; 3],
    zeros: [u8; 3],
}

impl Default for Extremes {
    fn default() -> Self {
        Extremes { lo: [f32::INFINITY; 3], hi: [f32::NEG_INFINITY; 3], zeros: [0; 3] }
    }
}

impl Extremes {
    fn add(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
            if p[k] == 0.0 {
                self.zeros[k] |= if p[k].is_sign_negative() { 2 } else { 1 };
            }
        }
    }

    /// An extreme of 0 takes the sign every zero on its axis has (both: `None`, which one `f32::min` keeps depends
    /// on the order the whole mesh is walked in); none met: `None`.
    fn finish(mut self) -> Result<Option<([f32; 3], [f32; 3])>> {
        for k in 0..3 {
            if !self.lo[k].is_finite() || !self.hi[k].is_finite() {
                return Ok(None);
            }
            for x in [&mut self.lo[k], &mut self.hi[k]] {
                if *x == 0.0 {
                    match self.zeros[k] {
                        1 => *x = 0.0,
                        2 => *x = -0.0,
                        _ => return Ok(None),
                    }
                }
            }
        }
        Ok(Some((self.lo, self.hi)))
    }
}

impl super::SceneSkin {
    /// Everything [`SceneSkin::deform_frame`](super::SceneSkin::deform_frame) reads of `frame`, as bits, appended
    /// to `out`: equal bits, the same mesh.
    pub fn input_bits(&self, frame: &crate::frame::Frame, out: &mut Vec<u64>) {
        if let Some(k) = self.shape_keys {
            out.extend(frame.shape_keys[k].iter().map(|x| x.to_bits()));
        }
        let bits = |m: &DMat4, out: &mut Vec<u64>| out.extend(m.to_cols_array().iter().map(|x| x.to_bits()));
        bits(&frame.matrix_world[self.object], out);
        for m in &self.skin.mods {
            let (ob, slot) = self.armatures[m.armature];
            bits(&frame.matrix_world[ob], out);
            for p in &frame.bones[slot] {
                bits(p, out);
            }
        }
    }
}
