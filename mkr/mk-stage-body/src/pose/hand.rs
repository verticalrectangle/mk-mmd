//! A member's hands at rest: the skin the grip solvers take, the hand the finger shapes are solved on, and the keys of its
//! fingers.

use super::keyed::{faded, put};
use crate::read::truthy;
use anyhow::{Result, anyhow};
use glam::DVec3;
use mk_base::bonemap;
use mk_base::pyjson::{Style, dumps};
use mk_base::xf::{Matrix3, Quaternion, Vector3};
use mk_build::fingers::{self as fg, Hand};
use mk_build::pose_math::keypress as kp;
use mk_ctx::hand::{CHAIN, RADIUS, skin};
use mk_ctx::keys::{How, key_bone_quats};
use mk_ctx::rig::{bone, palm_normal, rest_rot};
use mk_ctx::{Ctx, Member, Named, Side, Table};
use mk_scene::Scene;
use mkr_solve::grip::hand::Skin;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// What has been read of the hands, the armature where it stands.
#[derive(Default)]
pub struct Read {
    skins: Vec<(Side, f64, Arc<Skin>)>,
    rest: [Option<Option<Arc<Hand>>>; 2],
    shapes: HashMap<(Side, String), Arc<Named<Quaternion>>>,
}

impl Read {
    pub fn skin(&mut self, sc: &mut Scene, m: &Member, side: Side, radius: f64) -> Result<Arc<Skin>> {
        if let Some(s) = self.skins.iter().find(|s| s.0 == side && s.1 == radius) {
            return Ok(s.2.clone());
        }
        let s = Arc::new(skin(sc, m.arm, &m.bones, side, radius)?);
        self.skins.push((side, radius, s.clone()));
        Ok(s)
    }

    /// The hand at rest in the world; None without its wrist, index and little finger bones.
    pub fn rest(&mut self, sc: &mut Scene, m: &Member, side: Side) -> Result<Option<Arc<Hand>>> {
        if self.rest[side as usize].is_none() {
            self.rest[side as usize] = Some(self.read_rest(sc, m, side)?.map(Arc::new));
        }
        Ok(self.rest[side as usize].clone().flatten())
    }

    fn read_rest(&mut self, sc: &mut Scene, m: &Member, side: Side) -> Result<Option<Hand>> {
        let bones = &m.bones;
        if ["wrist", "index1", "little1"].iter().any(|k| !bones.has(&side.of(k))) {
            return Ok(None);
        }
        let world = sc.world(m.arm)?;
        let mut hand = Hand { palm: palm_normal(sc, m, side)?.into(), ..Hand::default() };
        for (points, (_, stems)) in hand.points.iter_mut().zip(bonemap::FINGERS) {
            let have: Vec<&str> = stems.iter().filter_map(|s| bones.get(&side.of(s))).collect();
            if have.len() < 2 {
                continue;
            }
            for b in &have {
                points.push((world * Vector3::from(bone(sc, m.arm, b)?.head_local)).into());
            }
            if !bones.has(&side.of(stems[3])) {
                points.push((world * Vector3::from(bone(sc, m.arm, have[have.len() - 1])?.tail_local)).into());
            }
        }
        // a hand the grips cannot read ends its fingers at their tip bones
        let Ok(skin) = self.skin(sc, m, side, RADIUS) else { return Ok(Some(hand)) };
        let mut own: [Vec<DVec3>; 5] = Default::default();
        for (v, w) in skin.v.iter().zip(skin.w.chunks_exact(CHAIN + 1)) {
            let top = (1..w.len()).fold(0, |a, b| if w[b] > w[a] { b } else { a });
            if top > 0 && top < CHAIN && (top - 1) % 4 == 2 {
                own[(top - 1) / 4].push(*v);
            }
        }
        for (f, own) in own.iter().enumerate() {
            let last = 1 + 4 * f + 2;
            if hand.points[f].is_empty() || skin.names[last].is_empty() {
                continue;
            }
            if let Some((tip, r)) = fg::finger_end(&skin.heads[last - 2..last + 2], own) {
                (hand.tips[f], hand.radii[f]) = (Some(tip), Some(r));
            }
        }
        Ok(Some(hand))
    }

    /// Every finger bone's own rotation in the shape `spec` (a preset's name or a table of degrees).
    pub fn shape(&mut self, sc: &mut Scene, m: &Member, side: Side, spec: &Value) -> Result<Arc<Named<Quaternion>>> {
        fg::curls(spec)?;
        fg::spreads(spec)?;
        let key = (side, dumps(spec, Style::PLAIN)?);
        if let Some(q) = self.shapes.get(&key) {
            return Ok(q.clone());
        }
        let mut out = Named::default();
        if let Some(hand) = self.rest(sc, m, side)? {
            let turns = fg::joints(&hand, spec, side.right()).map_err(|e| anyhow!("{} {} hand: {e}", sc[m.arm].name, side.letter()))?;
            // a thumb solved on the other fingers comes after them
            let last = matches!(fg::thumb_mode(spec), Some(fg::Thumb::Ring | fg::Thumb::Cross));
            let order = if last { [1, 2, 3, 4, 0] } else { [0, 1, 2, 3, 4] };
            for f in order {
                let bones = bonemap::FINGERS[f].1.iter().filter_map(|s| m.bones.get(&side.of(s))).take(3);
                for (b, r) in bones.zip(turns[f].iter().flatten()) {
                    out.insert(b, local(rest_rot(sc, m.arm, b)?, Matrix3::from(*r))?);
                }
            }
        }
        let out = Arc::new(out);
        self.shapes.insert(key, out.clone());
        Ok(out)
    }
}

/// A rotation in the world's axes as a bone's own, `b` its rest rotation.
pub fn local(b: Matrix3, r: Matrix3) -> Result<Quaternion> {
    let inv = b.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))?;
    Ok((inv * r * b).to_quaternion())
}

/// A hand of a member at rest in the world.
pub fn hand_rest(ctx: &mut Ctx, name: &str, side: Side) -> Result<Option<Hand>> {
    let m = ctx.cast.get(name).ok_or_else(|| anyhow!("no cast member {name}"))?.clone();
    Ok(Read::default().rest(&mut ctx.sc, &m, side)?.map(Arc::unwrap_or_clone))
}

/// Which finger bones give way to a motion strip while their hand is let go: the IK's frames and shares, and the bones
/// some strip plays.
pub struct Fade<'a> {
    pub frames: &'a [f64],
    pub shares: &'a [f64],
    pub driven: &'a HashSet<String>,
}

/// Keys a hand's fingers: its own shape (`fingers`, else flat) from the settle's end `f1` on, then each key's at its time
/// and the fingers that go down on keys, eased between; none before the settle.
pub fn key_fingers(ctx: &mut Ctx, read: &mut Read, m: &Member, side: Side, h: &Table, fade: Option<Fade>) -> Result<()> {
    let (f0, f1) = (ctx.start as f64, ctx.settled() as f64);
    let flat = json!("flat");
    let own = h.get("fingers").filter(|v| truthy(v)).unwrap_or(&flat);
    let mut seq = vec![(f1, read.shape(&mut ctx.sc, m, side, own)?)];
    for (t, k) in super::keyed::timed(h)? {
        if let Some(shape) = k.get("fingers").filter(|v| truthy(v)) {
            put(&mut seq, ctx.frame(t).max(f1), read.shape(&mut ctx.sc, m, side, shape)?);
        }
    }
    if let Some(presses) = h.get("presses").filter(|v| truthy(v)) {
        let mut lengths = [None; 5];
        if let Some(rest) = read.rest(&mut ctx.sc, m, side)? {
            for (l, p) in lengths.iter_mut().zip(&rest.points).filter(|(_, p)| p.len() >= 4) {
                *l = Some(std::array::from_fn(|i| (p[i + 1] - p[i]).length()));
            }
        }
        for (t, shape) in kp::finger_keys(own, presses, "presses", &lengths)? {
            let f = ctx.frame(t);
            if f > f1 {
                let mut spec: Table = fg::FINGERS.iter().zip(shape.curls).map(|(n, c)| ((*n).to_owned(), json!(c))).collect();
                spec.insert("spread".into(), shape.spread.into());
                put(&mut seq, f, read.shape(&mut ctx.sc, m, side, &spec.into())?);
            }
        }
    }
    seq.sort_by(|a, b| a.0.total_cmp(&b.0));
    let frames: Vec<f64> = std::iter::once(f0).chain(seq.iter().map(|s| s.0)).collect();
    for (b, _) in seq[0].1.iter() {
        let turn = |s: &Named<Quaternion>| s.get(b).copied().ok_or_else(|| anyhow!("{b}: a shape leaves the finger out"));
        let quats: Vec<Quaternion> = std::iter::once(Ok(Quaternion::IDENTITY)).chain(seq.iter().map(|s| turn(&s.1))).collect::<Result<_>>()?;
        match fade.as_ref().filter(|f| f.driven.contains(b)) {
            Some(f) => {
                let (frames, quats) = faded(&frames, quats, f.frames, f.shares)?;
                key_bone_quats(&mut ctx.sc, m.arm, b, &frames, &quats, How::BEZIER)?;
            }
            None => key_bone_quats(&mut ctx.sc, m.arm, b, &frames, &quats, How::BEZIER)?,
        }
    }
    Ok(())
}
