//! Animation: curves' keys, drivers, actions and NLA strips.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail, ensure};
use mkr_rig::fcurve::{self, Extrapolation, Interpolation, ValueKind};
use mkr_rig::handles::{self, Cycles, Ends, HandleType, Smoothing};
use mkr_rig::scene::{Action, AnimData, Driver, DriverVar, FCurve, Generic, IdRef, Kind, NlaStrip, NlaTrack, OwnKeys, Owner, Scene as Doc};
use rayon::prelude::*;

pub use mkr_rig::scene::Interp;

use crate::ids::{ActionId, Data, FCurveId, collection_kind, id_type};
use crate::scene::{Scene, unique};
use crate::{defaults, path};

/// Handle type codes, as [`Keys`] and the scene file hold them.
const AUTO_CLAMPED: u8 = 4;

/// How [`Scene::key`] writes.
#[derive(Debug, Clone)]
pub struct KeyOptions {
    pub interp: Interp,
    /// The curve's keys are replaced; else those outside the new keys' range stay.
    pub replace: bool,
    /// The action group of a curve made.
    pub group: Option<String>,
    /// Written on the curve when given: whether it goes on in a line past its ends (a new one holds).
    pub linear_ends: Option<bool>,
}
impl Default for KeyOptions {
    fn default() -> Self {
        KeyOptions { interp: Interp::Bezier, replace: true, group: None, linear_ends: None }
    }
}
impl KeyOptions {
    pub fn interp(interp: Interp) -> Self {
        KeyOptions { interp, ..Default::default() }
    }
}

/// One curve's keys to write ([`Scene::key_many`]).
#[derive(Debug, Clone)]
pub struct KeyWrite<'a> {
    pub owner: Data,
    pub path: &'a str,
    pub index: i32,
    pub frames: &'a [f64],
    pub values: &'a [f64],
    pub options: KeyOptions,
}

/// An F-curve's keys, as structure of arrays. Frames and values are the stored 32-bit floats.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Keys {
    pub frame: Vec<f64>,
    pub value: Vec<f64>,
    /// [`Interp`] codes.
    pub interp: Vec<u8>,
    /// (frame, value) of each key's handles.
    pub left: Vec<[f64; 2]>,
    pub right: Vec<[f64; 2]>,
    /// Handle types: FREE 0, AUTO 1, VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4.
    pub left_type: Vec<u8>,
    pub right_type: Vec<u8>,
    /// AUTO 0, EASE_IN 1, EASE_OUT 2, EASE_IN_OUT 3.
    pub easing: Vec<u8>,
    pub linear_ends: bool,
    /// How many F-curve modifiers the curve has.
    pub modifiers: usize,
    pub mute: bool,
}
impl Keys {
    pub fn len(&self) -> usize {
        self.frame.len()
    }
    pub fn is_empty(&self) -> bool {
        self.frame.is_empty()
    }
}

/// An NLA strip: the datablock whose animation holds it, and its name (unique there).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StripId {
    pub owner: Data,
    pub name: String,
}

fn handle_type(c: u8) -> HandleType {
    match c {
        0 => HandleType::Free,
        1 => HandleType::Auto,
        2 => HandleType::Vector,
        3 => HandleType::Aligned,
        _ => HandleType::AutoClamped,
    }
}

/// What a curve's handles see past its ends.
fn ends(f: &FCurve) -> Result<Ends> {
    let cycles = match f.modifiers.first() {
        Some(m) if m.kind()? == "CYCLES" => Some(Cycles {
            mode_before: m.str("mode_before")?,
            mode_after: m.str("mode_after")?,
            cycles_before: m.i64("cycles_before")?,
            cycles_after: m.i64("cycles_after")?,
            use_restricted_range: m.bool("use_restricted_range")?,
            mute: m.bool("mute")?,
            use_influence: m.bool("use_influence")?,
        }),
        _ => None,
    };
    Ends::new(&f.extrapolation, cycles.as_ref())
}

/// A curve's keys in writing order, before Blender's `FCurve.update`.
struct Raw {
    frame: Vec<f64>,
    value: Vec<f64>,
    interp: Vec<u8>,
    types: Vec<[u8; 2]>,
    easing: Vec<u8>,
    /// Left and right handle (frame, value).
    handles: Vec<[f64; 4]>,
    bap: Vec<[f32; 3]>,
}

impl Raw {
    /// New keys: Blender's defaults (automatic clamped handles).
    fn new(frame: impl IntoIterator<Item = f64>, value: impl IntoIterator<Item = f64>, interp: Interp) -> Raw {
        let frame: Vec<f64> = frame.into_iter().map(|x| x as f32 as f64).collect();
        let n = frame.len();
        Raw {
            value: value.into_iter().map(|x| x as f32 as f64).collect(),
            interp: vec![interp as u8; n],
            types: vec![[AUTO_CLAMPED; 2]; n],
            easing: vec![0; n],
            handles: vec![[0.0; 4]; n],
            bap: vec![[0.0; 3]; n],
            frame,
        }
    }
    fn of(doc: &Doc, f: &FCurve) -> Raw {
        let k = doc.curve_keys(f);
        let mut r = Raw::new(k.frame.iter().map(|&x| x as f64), k.value.iter().map(|&x| x as f64), Interp::Bezier);
        r.interp.copy_from_slice(k.interp);
        for i in 0..k.len() {
            r.handles[i] = [r.frame[i], r.value[i], r.frame[i], r.value[i]];
            if let Some(e) = &k.ext {
                let x = e.f32[i];
                r.handles[i] = [x[0] as f64, x[1] as f64, x[2] as f64, x[3] as f64];
                r.bap[i] = [x[4], x[5], x[6]];
                r.types[i] = [e.u8[i][0], e.u8[i][1]];
                r.easing[i] = e.u8[i][2];
            }
        }
        r
    }
    /// Blender's `FCurve.update`: keys sorted, near ones merged, the handles their types call for computed.
    fn update(mut self, f: &FCurve) -> Result<OwnKeys> {
        // Sorted and further apart than any merge: as written.
        if self.frame.windows(2).any(|w| !(w[1] - w[0] > 0.0101)) || self.frame.iter().any(|f| !f.is_finite()) {
            let kept = handles::normalise_keys(&self.frame)?;
            let pick = |v: &[u8]| kept.iter().map(|k| v[k.from]).collect::<Vec<u8>>();
            self = Raw {
                value: kept.iter().map(|k| self.value[k.from]).collect(),
                interp: pick(&self.interp),
                types: kept.iter().map(|k| self.types[k.from]).collect(),
                easing: pick(&self.easing),
                handles: kept
                    .iter()
                    .map(|k| {
                        let (h, d) = (self.handles[k.from], k.frame - self.frame[k.from]);
                        [h[0] + d, h[1], h[2] + d, h[3]]
                    })
                    .collect(),
                bap: kept.iter().map(|k| self.bap[k.from]).collect(),
                frame: kept.iter().map(|k| k.frame).collect(),
            };
        }
        let curved = self.interp.iter().any(|&i| i > Interp::Linear as u8);
        if curved {
            let side = |s: usize| self.types.iter().map(|t| handle_type(t[s])).collect::<Vec<_>>();
            let smoothing = Smoothing::from_blender(&f.auto_smoothing)?;
            handles::recalc_handles(&self.frame, &self.value, &side(0), &side(1), smoothing, ends(f)?, &mut self.handles)?;
        }
        Ok(self.finish())
    }
    /// The columns as the scene keeps them.
    fn finish(self) -> OwnKeys {
        let curved = self.interp.iter().any(|&i| i > Interp::Linear as u8);
        let n = if curved { self.frame.len() } else { 0 };
        OwnKeys {
            frame: self.frame.iter().map(|&x| x as f32).collect(),
            value: self.value.iter().map(|&x| x as f32).collect(),
            ext_f32: (0..n)
                .map(|i| {
                    let (h, b) = (self.handles[i], self.bap[i]);
                    [h[0] as f32, h[1] as f32, h[2] as f32, h[3] as f32, b[0], b[1], b[2]]
                })
                .collect(),
            ext_u8: (0..n).map(|i| [self.types[i][0], self.types[i][1], self.easing[i]]).collect(),
            interp: self.interp,
        }
    }
}

/// Whether a segment of the curve shows its holding and rounding flags: keys that differ, the left not constant.
pub(crate) fn shows_flags(k: &OwnKeys) -> bool {
    (1..k.frame.len()).any(|i| k.value[i] != k.value[i - 1] && k.interp[i - 1] != Interp::Constant as u8)
}

impl Scene {
    // ------------------------------------------------------------------------------------------------ animation data
    /// How the scene names a datablock's animation.
    pub fn owner(&self, d: Data) -> Owner {
        let o = |collection: &str, name: &str| Owner { collection: collection.into(), name: name.into(), embedded: None };
        match d {
            Data::Object(i) => o("objects", &self[i].name),
            Data::Armature(i) => o("armatures", &self[i].name),
            Data::Mesh(i) => o("meshes", &self[i].name),
            Data::Keys(i) => o("shape_keys", &self[i].name),
            Data::Curve(i) => o("curves", &self[i].name),
            Data::Camera(i) => o("cameras", &self[i].name),
            Data::Light(i) => o("lights", &self[i].name),
            Data::Material(i) => o("materials", &self[i].name),
            Data::NodeTree(i) => Owner { embedded: Some("node_tree".into()), ..o("materials", &self[i].name) },
            Data::World(i) => o("worlds", &self[i].name),
            Data::WorldTree(i) => Owner { embedded: Some("node_tree".into()), ..o("worlds", &self[i].name) },
            Data::Group(i) => o("node_groups", &self.doc.node_groups[i as usize]),
            Data::Scene => o("scenes", &self.doc.scene.name),
        }
    }
    /// Every datablock's animation data, in the document's order.
    pub fn anims(&self) -> impl Iterator<Item = &AnimData> {
        self.doc.anim.iter().map(|a| &**a)
    }
    /// A datablock's animation data: its action, NLA tracks and drivers.
    pub fn anim(&self, d: impl Into<Data>) -> Option<&AnimData> {
        self.doc.anim_index(&self.owner(d.into())).map(|i| &*self.doc.anim[i])
    }
    pub(crate) fn edit_anim(&mut self, i: usize) -> &mut AnimData {
        self.pay_animated(i);
        self.now += 1;
        self.structure = self.now;
        self.anim_written[i] = self.now;
        Arc::make_mut(&mut self.doc.anim[i])
    }
    fn anim_at(&mut self, d: Data) -> Result<usize> {
        let owner = self.owner(d);
        if let Some(i) = self.doc.anim_index(&owner) {
            return Ok(i);
        }
        let mut a: AnimData = defaults::record("anim")?;
        a.owner = owner;
        self.anim_written.push(0);
        self.doc.add_anim(a)
    }
    /// A datablock's animation data to write to, made when it has none.
    pub fn anim_mut(&mut self, d: impl Into<Data>) -> Result<&mut AnimData> {
        let i = self.anim_at(d.into())?;
        Ok(self.edit_anim(i))
    }
    /// Removes a datablock's animation data (its action stays in the scene).
    pub fn clear_anim(&mut self, d: impl Into<Data>) {
        if let Some(i) = self.doc.anim_index(&self.owner(d.into())) {
            self.pay_animated(i);
            self.doc.remove_anim(i);
            self.anim_written.remove(i);
            self.now += 1;
            self.structure = self.now;
        }
    }
    /// The action a datablock plays.
    pub fn action_of(&self, d: impl Into<Data>) -> Option<ActionId> {
        self.anim(d)?.action.as_deref().and_then(|a| self.find(a))
    }
    /// Gives a datablock an action. One made for another kind of datablock is left unassigned, as Blender does.
    pub fn set_action(&mut self, d: impl Into<Data>, action: Option<ActionId>) -> Result<()> {
        let d = d.into();
        let i = self.anim_at(d)?;
        let Some(a) = action else {
            self.edit_anim(i).action = None;
            return Ok(());
        };
        let owner = &self.doc.anim[i].owner;
        let root = match (&owner.embedded, owner.collection.as_str()) {
            (Some(_), _) => "NODETREE",
            (None, "scenes") => "SCENE",
            (None, c) => collection_kind(c).map_or("", id_type),
        };
        if self[a].id_root.is_empty() {
            self.edit(a).id_root = root.into();
        } else if self[a].id_root != root {
            return Ok(());
        }
        let name = self[a].name.clone();
        self.edit_anim(i).action = Some(name);
        Ok(())
    }
    /// A new action under Blender's unique name.
    pub fn make_action(&mut self, name: &str) -> Result<ActionId> {
        let mut a: Action = defaults::record("action")?;
        a.name = name.into();
        Ok(self.add(a))
    }
    /// The action a datablock plays, made and assigned when it has none (named `name`, else `<owner>_act`).
    pub fn action_for(&mut self, d: impl Into<Data>, name: Option<&str>) -> Result<ActionId> {
        let d = d.into();
        if let Some(a) = self.action_of(d) {
            return Ok(a);
        }
        let name = name.map_or_else(|| format!("{}_act", self.owner(d).name), String::from);
        let a = self.make_action(&name)?;
        self.set_action(d, Some(a))?;
        Ok(a)
    }

    // -------------------------------------------------------------------------------------------------------- curves
    /// The curve an action, a driver or a strip names by its index.
    pub fn curve_id(&self, index: usize) -> FCurveId {
        assert!(index < self.doc.fcurves.len(), "F-curve {index} of {}", self.doc.fcurves.len());
        FCurveId(index as u32)
    }
    /// An action's curve of `path`[`index`].
    pub fn action_curve(&mut self, a: ActionId, path: &str, index: i32) -> Option<FCurveId> {
        let i = self.at(a);
        let doc = &self.doc;
        let list = &doc.actions[i].fcurves;
        let (n, by) = self.curves_of.entry(a.slot).or_default();
        if *n > list.len() {
            (*n, *by) = Default::default();
        }
        for &c in &list[*n..] {
            let f = &doc.fcurves[c];
            match by.get_mut(&f.data_path) {
                Some(v) => v.push((f.array_index, c as u32)),
                None => {
                    by.insert(f.data_path.clone(), vec![(f.array_index, c as u32)]);
                }
            }
        }
        *n = list.len();
        by.get(path)?.iter().find(|x| x.0 == index).map(|x| FCurveId(x.1))
    }
    /// A datablock's F-curve of `path`[`index`] in its action.
    pub fn fcurve(&mut self, d: impl Into<Data>, path: &str, index: i32) -> Option<FCurveId> {
        let a = self.action_of(d)?;
        self.action_curve(a, path, index)
    }
    pub(crate) fn new_fcurve(&mut self, f: FCurve) -> FCurveId {
        self.now += 1;
        self.structure = self.now;
        self.doc.fcurves.push(Arc::new(f));
        self.curve_written.push(self.now);
        FCurveId(self.doc.fcurves.len() as u32 - 1)
    }
    fn curve_for(&mut self, d: Data, path: &str, index: i32, group: Option<&str>) -> Result<FCurveId> {
        let a = self.action_for(d, None)?;
        self.curve_in(a, path, index, group)
    }
    /// An action's curve of `path`[`index`], made (without keys) when it has none.
    pub fn curve_in(&mut self, a: ActionId, path: &str, index: i32, group: Option<&str>) -> Result<FCurveId> {
        if let Some(c) = self.action_curve(a, path, index) {
            return Ok(c);
        }
        let mut f: FCurve = blank_curve();
        f.data_path = path.into();
        f.array_index = index;
        f.group = group.filter(|g| !g.is_empty()).map(String::from);
        f.set_own(OwnKeys::default());
        let c = self.new_fcurve(f);
        self.stand.fresh.insert(c.0);
        self.edit(a).fcurves.push(c.index());
        Ok(c)
    }
    /// Takes a curve out of an action.
    pub fn remove_curve(&mut self, a: ActionId, c: FCurveId) -> Result<()> {
        ensure!(self[a].fcurves.contains(&c.index()), "F-Curve '{}[{}]' not found in action '{}'", self[c].data_path, self[c].array_index, self[a].name);
        for i in 0..self.doc.anim.len() {
            let name = &self[a].name;
            let mut plays = self.doc.anim[i].action.as_ref() == Some(name);
            for t in &self.doc.anim[i].nla_tracks {
                crate::graph::each_strip(&t.strips, &mut |s| plays |= s.action.as_ref() == Some(name));
            }
            if plays {
                self.pay_animated(i);
            }
        }
        self.edit(a).fcurves.retain(|&x| x != c.index());
        self.curves_of.remove(&a.slot);
        Ok(())
    }

    /// Writes the keys (frames, values) of `owner`'s F-curve `path`[`index`] in one go. Its action is made when it has
    /// none (`<owner>_act`) and the curve when the action lacks it. Every key gets the interpolation of `options`;
    /// Bezier keys get automatic clamped handles, computed as Blender's `FCurve.update` does (keys sorted, those
    /// nearer than 0.01 merged). Values are stored in 32 bits.
    pub fn key(
        &mut self,
        owner: impl Into<Data>,
        path: &str,
        index: i32,
        frames: &[f64],
        values: &[f64],
        options: KeyOptions,
    ) -> Result<FCurveId> {
        let w = KeyWrite { owner: owner.into(), path, index, frames, values, options };
        Ok(self.key_many(std::slice::from_ref(&w))?[0])
    }
    /// [`Scene::key`] for many curves, as those calls in that order; the keys are computed on every core.
    pub fn key_many(&mut self, writes: &[KeyWrite]) -> Result<Vec<FCurveId>> {
        let mut ids = Vec::with_capacity(writes.len());
        let mut last = HashMap::with_capacity(writes.len());
        let mut twice = false;
        for w in writes {
            ensure!(w.frames.len() == w.values.len(), "key '{}[{}]': {} frames, {} values", w.path, w.index, w.frames.len(), w.values.len());
            let c = self.curve_for(w.owner, w.path, w.index, w.options.group.as_deref())?;
            twice |= last.insert(c, ()).is_some();
            ids.push(c);
        }
        if twice {
            for (w, &c) in writes.iter().zip(&ids) {
                let k = self.keys_for(w, c)?;
                self.put_written(w, c, k);
            }
            return Ok(ids);
        }
        let this = &*self;
        let made: Vec<OwnKeys> = if writes.iter().map(|w| w.frames.len()).sum::<usize>() > 4096 {
            writes.par_iter().zip(&ids).map(|(w, &c)| this.keys_for(w, c)).collect::<Result<_>>()?
        } else {
            writes.iter().zip(&ids).map(|(w, &c)| this.keys_for(w, c)).collect::<Result<_>>()?
        };
        for ((w, &c), k) in writes.iter().zip(&ids).zip(made) {
            self.put_written(w, c, k);
        }
        Ok(ids)
    }
    fn keys_for(&self, w: &KeyWrite, c: FCurveId) -> Result<OwnKeys> {
        let f = &self[c];
        let old = self.doc.curve_keys(f);
        if w.options.replace || old.is_empty() || w.frames.is_empty() {
            return Raw::new(w.frames.iter().copied(), w.values.iter().copied(), w.options.interp).update(f);
        }
        // The old keys outside the new ones' range stay; on a tie the old one comes first.
        let (lo, hi) = w.frames.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
        let mut all: Vec<(f64, f64)> = (0..old.len())
            .map(|i| (old.frame[i] as f64, old.value[i] as f64))
            .filter(|k| k.0 < lo - 1e-6 || k.0 > hi + 1e-6)
            .chain(w.frames.iter().copied().zip(w.values.iter().copied()))
            .collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        Raw::new(all.iter().map(|k| k.0), all.iter().map(|k| k.1), w.options.interp).update(f)
    }
    fn put_written(&mut self, w: &KeyWrite, c: FCurveId, k: OwnKeys) {
        let flags = self.stand.fresh.contains(&c.0).then(|| {
            let kind = self.value_kind(w.owner, w.path, w.index);
            let float = kind.is_none_or(|(_, discrete, integer)| !discrete && !integer);
            (float || shows_flags(&k)).then_some(false)
        });
        self.put_own(c, k);
        let f = Arc::get_mut(&mut self.doc.fcurves[c.index()]).expect("a record just made");
        if let Some(l) = w.options.linear_ends {
            f.extrapolation = if l { "LINEAR" } else { "CONSTANT" }.into();
        }
        if let Some(flags) = flags {
            (f.discrete, f.integer) = (flags, flags);
        }
    }
    fn put_own(&mut self, c: FCurveId, k: OwnKeys) {
        self.now += 1;
        self.curve_written[c.index()] = self.now;
        let f = &mut self.doc.fcurves[c.index()];
        let mut new = FCurve::clone(f);
        new.set_own(k);
        *f = Arc::new(new);
    }
    /// The stored value a path names: it, whether it is a boolean, whether it is an integer or a boolean.
    fn value_kind(&mut self, d: Data, path: &str, index: i32) -> Option<(f64, bool, bool)> {
        let u = self.unit(d)?;
        let i = self.unit_index(u)?;
        path::cell(&mut self.doc, u.kind, i, path)?.kind(index.max(0) as usize)
    }

    fn read_keys(&self, c: FCurveId) -> Keys {
        let f = &self[c];
        let mut r = Raw::of(&self.doc, f);
        if f.own.is_some() && f.ext.is_none() {
            // Straight keys written here: their handles change nothing and are not kept, but a reader is given Blender's.
            let auto = vec![HandleType::AutoClamped; r.frame.len()];
            if let (Ok(s), Ok(e)) = (Smoothing::from_blender(&f.auto_smoothing), ends(f)) {
                r.handles.fill([0.0; 4]);
                let _ = handles::recalc_handles(&r.frame, &r.value, &auto, &auto, s, e, &mut r.handles);
            }
        }
        Keys {
            left: r.handles.iter().map(|h| [h[0], h[1]]).collect(),
            right: r.handles.iter().map(|h| [h[2], h[3]]).collect(),
            left_type: r.types.iter().map(|t| t[0]).collect(),
            right_type: r.types.iter().map(|t| t[1]).collect(),
            frame: r.frame,
            value: r.value,
            interp: r.interp,
            easing: r.easing,
            linear_ends: f.extrapolation == "LINEAR",
            modifiers: f.modifiers.len(),
            mute: f.mute,
        }
    }
    /// `owner`'s F-curve `path`[`index`] in its action, or `None` when it has no such curve.
    pub fn keys(&mut self, owner: impl Into<Data>, path: &str, index: i32) -> Option<Keys> {
        self.fcurve(owner, path, index).map(|c| self.read_keys(c))
    }
    /// A curve's keys.
    pub fn curve_keys(&self, c: FCurveId) -> Keys {
        self.read_keys(c)
    }
    /// A curve's keys as the scene holds them, without a copy.
    pub fn key_slices(&self, c: FCurveId) -> mkr_rig::scene::CurveKeys<'_> {
        self.doc.curve_keys(&self[c])
    }
    /// Makes a curve's keys those of `keys` (handles, types and easing with them), sorted, with the handles their types
    /// call for computed as Blender's `FCurve.update` does. For keys read with [`Scene::keys`], changed and written
    /// back.
    pub fn put(&mut self, c: FCurveId, keys: &Keys) -> Result<()> {
        let n = keys.len();
        let mut r = Raw::new(keys.frame.iter().copied(), keys.value.iter().copied(), Interp::Bezier);
        ensure!(keys.value.len() == n && keys.interp.len() == n && keys.left.len() == n && keys.right.len() == n, "put: columns of different lengths");
        r.interp.copy_from_slice(&keys.interp);
        for i in 0..n {
            let f = |x: f64| x as f32 as f64;
            r.handles[i] = [f(keys.left[i][0]), f(keys.left[i][1]), f(keys.right[i][0]), f(keys.right[i][1])];
            r.types[i] = [
                keys.left_type.get(i).copied().unwrap_or(AUTO_CLAMPED),
                keys.right_type.get(i).copied().unwrap_or(AUTO_CLAMPED),
            ];
            r.easing[i] = keys.easing.get(i).copied().unwrap_or(0);
        }
        let k = r.update(&self[c])?;
        self.put_own(c, k);
        Ok(())
    }
    /// Makes a curve's keys `keys` as they are: nothing sorted, no handle computed.
    pub fn put_exact(&mut self, c: FCurveId, keys: OwnKeys) {
        self.put_own(c, keys);
    }

    /// An F-curve's values on `frames` (between two is allowed), as Blender's `FCurve.evaluate`; `None` when `owner`
    /// has no such curve.
    pub fn curve(&mut self, owner: impl Into<Data>, path: &str, index: i32, frames: &[f64]) -> Result<Option<Vec<f64>>> {
        self.fcurve(owner, path, index).map(|c| self.curve_values(c, frames)).transpose()
    }
    /// The values of a curve on `frames`.
    pub fn curve_values(&self, c: FCurveId, frames: &[f64]) -> Result<Vec<f64>> {
        let f = &self[c];
        ensure!(f.modifiers.is_empty(), "sc.curve('{}'): F-curve modifiers: not modelled", f.data_path);
        let k = self.doc.curve_keys(f);
        let mut out = vec![0.0; frames.len()];
        if k.is_empty() {
            return Ok(out);
        }
        let keys = (0..k.len())
            .map(|i| {
                let at = [k.frame[i] as f64, k.value[i] as f64];
                let interpolation = match Interp::from_code(k.interp[i])? {
                    Interp::Constant => Interpolation::Constant,
                    Interp::Linear => Interpolation::Linear,
                    Interp::Bezier => Interpolation::Bezier,
                    e => bail!("fcurve: keyframe interpolation {e:?} (an easing) is not implemented"),
                };
                let (left, right) = k.ext.as_ref().map_or((at, at), |e| {
                    (e.handle_left(i).map(|x| x as f64), e.handle_right(i).map(|x| x as f64))
                });
                Ok(fcurve::Key { frame: at[0], value: at[1], left, right, interpolation })
            })
            .collect::<Result<Vec<_>>>()?;
        let kind = ValueKind { discrete: f.discrete == Some(true), integer: f.integer == Some(true) };
        let c = fcurve::Curve::new(keys, Extrapolation::from_blender(&f.extrapolation)?, kind, &[])?;
        if frames.windows(2).all(|w| w[0] <= w[1]) {
            c.sample(frames, &mut out);
        } else {
            out.iter_mut().zip(frames).for_each(|(o, &f)| *o = c.eval(f));
        }
        Ok(out)
    }

    /// A stored value as Python writes it.
    fn stored_as_text(&mut self, owner: Data, path: &str, index: i32) -> Option<String> {
        let u = self.unit(owner)?;
        self.pay(u);
        let i = self.unit_index(u)?;
        let (v, flag, integer) = path::cell(&mut self.doc, u.kind, i, path)?.kind(index.max(0) as usize)?;
        Some(match (flag, integer) {
            (true, _) => if v != 0.0 { "True" } else { "False" }.into(),
            (_, true) => (v as i64).to_string(),
            _ => mk_base::pyjson::float(v),
        })
    }

    /// The stored value of `owner`'s `path` where the scene stands (item `index` of an array): a flag as 0 or 1.
    /// `Err` for a property it has not, or that is no number.
    pub fn value(&mut self, owner: impl Into<Data>, path: &str, index: i32) -> Result<f64> {
        let d = owner.into();
        let name = self.owner(d).name;
        let missing = || anyhow!("value: '{name}' has no property '{path}' ({index})");
        let u = self.unit(d).ok_or_else(missing)?;
        self.pay(u);
        let i = self.unit_index(u).ok_or_else(missing)?;
        let cell = path::cell(&mut self.doc, u.kind, i, path).ok_or_else(missing)?;
        cell.get(usize::try_from(index)?).ok_or_else(missing)
    }

    /// Keys the stored value of `owner`'s `path` (every item of an array when `index` is `None`) on `frame`, with
    /// Blender's defaults for an inserted key: the owner's action made as `<owner>Action`, Bezier, automatic clamped
    /// handles; a key on that frame takes the value.
    pub fn key_insert(&mut self, owner: impl Into<Data>, path: &str, frame: f64, index: Option<i32>) -> Result<()> {
        let d = owner.into();
        let name = self.owner(d).name;
        let u = self.unit(d).ok_or_else(|| anyhow!("key_insert: '{name}' has no stored values"))?;
        self.pay(u);
        let missing = || anyhow!("key_insert: '{name}' has no property '{path}'");
        let i = self.unit_index(u).ok_or_else(missing)?;
        let cell = path::cell(&mut self.doc, u.kind, i, path).ok_or_else(missing)?;
        let items: Vec<i32> = match (cell.len(), index) {
            (Some(n), None) => (0..n as i32).collect(),
            (_, i) => vec![i.unwrap_or(0).max(0)],
        };
        let values: Vec<_> = items.iter().map(|&i| cell.kind(i as usize).map(|k| (i, k)).ok_or_else(missing)).collect::<Result<_>>()?;
        let a = self.action_for(d, Some(&format!("{name}Action")))?;
        for (i, (v, discrete, integer)) in values {
            let c = self.curve_in(a, path, i, None)?;
            let mut r = Raw::of(&self.doc, &self[c]);
            match r.frame.iter().position(|&f| (f - frame).abs() < 1e-3) {
                Some(k) => {
                    // Its handles go with it.
                    let dv = v as f32 as f64 - r.value[k];
                    r.value[k] += dv;
                    r.handles[k][1] += dv;
                    r.handles[k][3] += dv;
                }
                None => {
                    let one = Raw::new([frame], [v], Interp::Bezier);
                    r.frame.extend(one.frame);
                    r.value.extend(one.value);
                    r.interp.extend(one.interp);
                    r.types.extend(one.types);
                    r.easing.extend(one.easing);
                    r.handles.extend(one.handles);
                    r.bap.extend(one.bap);
                }
            }
            let k = r.update(&self[c])?;
            self.put_own(c, k);
            self.stand.true_flags.insert(c.0);
            let f = Arc::get_mut(&mut self.doc.fcurves[c.index()]).expect("a record just made");
            (f.discrete, f.integer) = (Some(discrete), Some(integer));
        }
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------------- drivers
    /// A driver on `owner`'s `path`[`index`]: `kind` `SCRIPTED`, `AVERAGE`, `SUM`, `MIN` or `MAX`; `variables`
    /// (name, datablock, data path), single properties in order. One already there is set again. Its curve.
    pub fn drive(
        &mut self,
        owner: impl Into<Data>,
        path: &str,
        index: i32,
        kind: &str,
        expression: &str,
        variables: &[(&str, Data, &str)],
    ) -> Result<FCurveId> {
        let owner = owner.into();
        let i = self.anim_at(owner)?;
        let mut vars = Vec::with_capacity(variables.len());
        for &(name, d, data_path) in variables {
            let o = self.owner(d);
            let id_type = match (&o.embedded, o.collection.as_str()) {
                (Some(_), _) => "NODETREE",
                (None, "scenes") => "SCENE",
                (None, c) => collection_kind(c).map_or("OBJECT", id_type),
            };
            let mut v: DriverVar = defaults::record("driver_variable")?;
            v.name = name.into();
            v.targets[0].id = Some(IdRef { id_type: id_type.into(), name: o.name, library: None });
            v.targets[0].data_path = data_path.into();
            // What the path resolves to where the scene stands is read again when the scene is written.
            v.targets[0].value = self.unit(d).and_then(|u| {
                let (kind, i, p) = self.through(u.kind, self.unit_index(u), data_path);
                let (value, b, int) = path::cell(&mut self.doc, kind, i?, &p)?.kind(0)?;
                Some(if b { (value != 0.0).into() } else if int { (value as i64).into() } else { value.into() })
            });
            vars.push(v);
        }
        let simple = if kind == "SCRIPTED" {
            simple_expression(expression, &variables.iter().map(|v| v.0).collect::<Vec<_>>())
        } else {
            Some(vars.is_empty())
        };
        let there = self.doc.anim[i].drivers.iter().position(|d| {
            let f = &self.doc.fcurves[d.fcurve];
            f.data_path == path && f.array_index == index.max(0)
        });
        let c = match there {
            Some(k) => {
                let d = &mut self.edit_anim(i).drivers[k];
                d.variables.extend(vars);
                d.kind = kind.into();
                if kind == "SCRIPTED" {
                    d.expression = expression.into();
                }
                d.is_simple_expression = simple;
                d.fcurve
            }
            None => {
                let (mut d, mut f) = blank_driver()?;
                f.data_path = path.into();
                f.array_index = index.max(0);
                f.set_own(OwnKeys::default());
                let c = self.new_fcurve(f);
                d.fcurve = c.index();
                d.kind = kind.into();
                if kind == "SCRIPTED" {
                    d.expression = expression.into();
                } else if let Some(v) = self.stored_as_text(owner, path, index) {
                    d.expression = v; // a new driver's, whatever its kind
                }
                d.is_simple_expression = simple;
                d.variables = vars;
                self.edit_anim(i).drivers.push(d);
                c.index()
            }
        };
        Ok(FCurveId(c as u32))
    }
    /// Changes the driver on `owner`'s `path`: the variables [`Scene::drive`] has no words for ([`transform_variable`]).
    pub fn edit_driver(&mut self, owner: impl Into<Data>, path: &str, index: i32, with: impl FnOnce(&mut Driver)) -> Result<()> {
        let i = self.anim_at(owner.into())?;
        let there = self.doc.anim[i].drivers.iter().position(|d| {
            let f = &self.doc.fcurves[d.fcurve];
            f.data_path == path && f.array_index == index.max(0)
        });
        let Some(k) = there else { bail!("there is no driver on {path}[{index}]") };
        let d = &mut self.edit_anim(i).drivers[k];
        with(d);
        if d.kind == "SCRIPTED" {
            d.is_simple_expression = simple_expression(&d.expression, &d.variables.iter().map(|v| v.name.as_str()).collect::<Vec<_>>());
        }
        Ok(())
    }
    /// A driver's variable that reads an object's turn or place in the world: `kind` `ROT_X`, `LOC_Z`... (Euler XYZ).
    pub fn transform_variable(&self, name: &str, ob: crate::ids::ObjectId, kind: &str) -> Result<DriverVar> {
        let mut v: DriverVar = defaults::record("driver_variable")?;
        (v.name, v.kind) = (name.into(), "TRANSFORMS".into());
        let t = &mut v.targets[0];
        t.id = Some(IdRef { id_type: "OBJECT".into(), name: self.owner(ob.into()).name, library: None });
        (t.transform_type, t.transform_space, t.rotation_mode) = (kind.into(), "WORLD_SPACE".into(), "XYZ".into());
        Ok(v)
    }
    /// Removes the driver on `owner`'s `path` (every item without `index`); whether there was one.
    pub fn undrive(&mut self, owner: impl Into<Data>, path: &str, index: Option<i32>) -> bool {
        let Some(i) = self.doc.anim_index(&self.owner(owner.into())) else { return false };
        let doc = &self.doc;
        let hit = |d: &Driver| {
            let f = &doc.fcurves[d.fcurve];
            f.data_path == path && index.is_none_or(|x| x == f.array_index)
        };
        let gone: Vec<usize> = doc.anim[i].drivers.iter().filter(|d| hit(d)).map(|d| d.fcurve).collect();
        if gone.is_empty() {
            return false;
        }
        self.edit_anim(i).drivers.retain(|d| !gone.contains(&d.fcurve));
        true
    }

    // -------------------------------------------------------------------------------------------------------- strips
    /// An NLA strip of `action` from frame `start` on `owner`'s track named `track` (made when missing, or without a
    /// name a new one): named after the action, as long as its range.
    pub fn make_strip(&mut self, owner: impl Into<Data>, action: ActionId, start: i32, track: Option<&str>) -> Result<StripId> {
        let owner = owner.into();
        let [a0, a1] = self.action_range(action);
        let name = self[action].name.clone();
        let i = self.anim_at(owner)?;
        let mut names = Vec::new();
        for t in &self.doc.anim[i].nla_tracks {
            crate::graph::each_strip(&t.strips, &mut |s| names.push(s.name.clone()));
        }
        let mut s: NlaStrip = defaults::record("strip")?;
        let (s0, s1) = (start as f64, (start as f64 + (a1 - a0)) as f32 as f64);
        s.name = unique(&name, |n| names.iter().any(|x| x == n));
        s.action = Some(name);
        (s.frame_start, s.frame_end, s.action_frame_start, s.action_frame_end) = (s0, s1, a0, a1);
        mirror_strip(&mut s);
        let id = StripId { owner, name: s.name.clone() };
        let tracks = &mut self.edit_anim(i).nla_tracks;
        let t = match track.and_then(|t| tracks.iter().position(|x| x.name == t)) {
            Some(t) => t,
            None => {
                let mut t: NlaTrack = defaults::record("nla_track")?;
                t.name = unique(track.unwrap_or(&t.name), |n| tracks.iter().any(|x| x.name == n));
                tracks.push(t);
                tracks.len() - 1
            }
        };
        let strips = &mut tracks[t].strips;
        ensure!(
            strips.iter().all(|x| s1 <= x.frame_start || s0 >= x.frame_end),
            "Error: Unable to add strip (the track does not have any space to accommodate this new strip)"
        );
        let at = strips.iter().position(|x| x.frame_start >= s0).unwrap_or(strips.len());
        strips.insert(at, s);
        Ok(id)
    }
    /// A strip of a datablock by name.
    pub fn strip(&self, id: &StripId) -> Option<&NlaStrip> {
        let mut found = None;
        for t in &self.anim(id.owner)?.nla_tracks {
            crate::graph::each_strip(&t.strips, &mut |s| {
                if s.name == id.name {
                    found = Some(s)
                }
            });
        }
        found
    }
    /// Changes a strip's settings; its frames then follow each other as Blender's setters make them when `with` sets
    /// `scale`, `repeat` or an action frame (the end is the start and the action's length by them), and its blends
    /// are kept within its length. `use_animated_influence` set gives it its `influence` curve.
    pub fn edit_strip(&mut self, id: &StripId, with: impl FnOnce(&mut NlaStrip)) -> Result<()> {
        let i = self.doc.anim_index(&self.owner(id.owner)).ok_or_else(|| anyhow!("no strip '{}'", id.name))?;
        let mut found = None;
        let mut with = Some(with);
        for t in &mut self.edit_anim(i).nla_tracks {
            crate::graph::each_strip_mut(&mut t.strips, &mut |s| {
                if s.name == id.name
                    && let Some(f) = with.take()
                {
                    let old = s.clone();
                    f(s);
                    follow_strip(&old, s);
                    mirror_strip(s);
                    found = Some(s.clone());
                }
            });
        }
        let s = found.ok_or_else(|| anyhow!("no strip '{}'", id.name))?;
        for (on, path) in [(s.use_animated_influence, "influence"), (s.use_animated_time, "strip_time")] {
            if on && !s.fcurves.iter().any(|&c| self.doc.fcurves[c].data_path == path) {
                let mut f = blank_curve();
                f.data_path = path.into();
                // The influence starts with one key at the strip's start, its handles at the origin.
                let mut r = Raw::new(Vec::new(), Vec::new(), Interp::Bezier);
                if path == "influence" {
                    r = Raw::new([s.frame_start], [s.influence], Interp::Bezier);
                }
                f.set_own(r.finish());
                let c = self.new_fcurve(f).index();
                for t in &mut self.edit_anim(i).nla_tracks {
                    crate::graph::each_strip_mut(&mut t.strips, &mut |x| {
                        if x.name == id.name {
                            x.fcurves.push(c);
                        }
                    });
                }
            }
        }
        Ok(())
    }
    /// Moves a strip to begin on frame `start`, its length kept (Blender's `frame_start_ui`, in 32 bits).
    pub fn move_strip(&mut self, id: &StripId, start: f64) -> Result<()> {
        self.edit_strip(id, |s| {
            let start = start as f32;
            s.frame_end = (start + (s.frame_end as f32 - s.frame_start as f32)) as f64;
            s.frame_start = start as f64;
        })
    }
    /// Gives a strip another name (Blender's unique one among its owner's strips).
    pub fn rename_strip(&mut self, id: &StripId, name: &str) -> Result<StripId> {
        let mut names = Vec::new();
        for t in self.anim(id.owner).map_or(&[][..], |a| &a.nla_tracks) {
            crate::graph::each_strip(&t.strips, &mut |s| names.push(s.name.clone()));
        }
        let to = unique(name, |n| n != id.name && names.iter().any(|x| x == n));
        self.edit_strip(id, |s| s.name.clone_from(&to))?;
        Ok(StripId { name: to, ..*id })
    }
    /// A strip's own curve (`influence`, `strip_time`).
    pub fn strip_curve(&self, id: &StripId, path: &str) -> Option<FCurveId> {
        self.strip(id)?.fcurves.iter().find(|&&c| self.doc.fcurves[c].data_path == path).map(|&c| FCurveId(c as u32))
    }
    /// Writes a curve's keys: [`Scene::key`] for one held by its id (a strip's own).
    pub fn key_curve(&mut self, c: FCurveId, frames: &[f64], values: &[f64], options: KeyOptions) -> Result<()> {
        let w = KeyWrite { owner: Data::Scene, path: "", index: 0, frames, values, options };
        let k = self.keys_for(&w, c)?;
        self.put_own(c, k);
        if let Some(l) = w.options.linear_ends {
            self.edit_fcurve(c).extrapolation = if l { "LINEAR" } else { "CONSTANT" }.into();
        }
        Ok(())
    }

    /// The frames an action's keys span (or its own range, when set).
    pub fn action_range(&self, a: ActionId) -> [f64; 2] {
        let a = &self[a];
        if a.use_frame_range { a.frame_range } else { key_range(&self.doc, &a.fcurves) }
    }
}

/// The first and last frame of the keys of `curves` (0, 0 without a key).
pub(crate) fn key_range(doc: &Doc, curves: &[usize]) -> [f64; 2] {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &c in curves {
        let k = doc.keys(c);
        if let (Some(&a), Some(&b)) = (k.frame.first(), k.frame.last()) {
            // Sorted in all but a curve put as it is.
            let (a, b) = if a <= b { (a, b) } else { (b, a) };
            lo = lo.min(a as f64);
            hi = hi.max(b as f64);
        }
    }
    if lo > hi { [0.0, 0.0] } else { [lo, hi] }
}

fn blank_curve() -> FCurve {
    static ONE: std::sync::LazyLock<FCurve> = std::sync::LazyLock::new(|| defaults::record("fcurve").expect("a curve"));
    ONE.clone()
}

fn blank_driver() -> Result<(Driver, FCurve)> {
    #[derive(serde::Deserialize)]
    struct New {
        #[serde(flatten)]
        driver: Driver,
        fcurve_record: FCurve,
    }
    let n: New = defaults::record("driver")?;
    Ok((n.driver, n.fcurve_record))
}

/// A strip's frames and blends after its settings changed, as Blender's setters make them one after another (frames,
/// then `blend_in`, then `blend_out`), in its 32-bit arithmetic.
fn follow_strip(old: &NlaStrip, s: &mut NlaStrip) {
    let f = |x: f64| x as f32;
    s.scale = f(s.scale).clamp(0.0001, 1000.0) as f64;
    s.repeat = f(s.repeat).clamp(0.01, 1000.0) as f64;
    if s.action_frame_start != old.action_frame_start {
        s.action_frame_start = s.action_frame_start.min(s.action_frame_end);
    } else if s.action_frame_end != old.action_frame_end {
        s.action_frame_end = s.action_frame_end.max(s.action_frame_start);
    }
    let length = |s: &NlaStrip| (s.action_frame_start, s.action_frame_end, s.scale, s.repeat);
    if length(s) != length(old) {
        let (a0, a1) = (f(s.action_frame_start), f(s.action_frame_end));
        let n = if a1 != a0 { a1 - a0 } else { 1.0 };
        s.frame_end = (f(s.frame_start) + n * f(s.scale) * f(s.repeat)) as f64;
    }
    for x in [&mut s.frame_start, &mut s.frame_end, &mut s.influence] {
        *x = *x as f32 as f64;
    }
    let n = f(s.frame_end) - f(s.frame_start);
    let within = |x: f32, other: f32| x.max(0.0).min((n - other).max(0.0));
    let (mut a, mut b) = (f(old.blend_in), f(old.blend_out));
    if !s.use_auto_blend && old.use_auto_blend {
        (a, b) = (0.0, 0.0);
    }
    a = within(a, b);
    b = within(b, a);
    if s.blend_in != old.blend_in {
        a = within(f(s.blend_in), b);
    }
    if s.blend_out != old.blend_out {
        b = within(f(s.blend_out), a);
    }
    (s.blend_in, s.blend_out) = (a as f64, b as f64);
}

/// The bag's copies of a strip's typed fields.
fn mirror_strip(s: &mut NlaStrip) {
    let v: [(&str, mkr_rig::scene::Val); 25] = [
        ("name", s.name.as_str().into()),
        ("frame_start", s.frame_start.into()),
        ("frame_end", s.frame_end.into()),
        ("frame_start_ui", s.frame_start.into()),
        ("frame_end_ui", s.frame_end.into()),
        ("frame_start_raw", s.frame_start.into()),
        ("frame_end_raw", s.frame_end.into()),
        ("action_frame_start", s.action_frame_start.into()),
        ("action_frame_end", s.action_frame_end.into()),
        ("scale", s.scale.into()),
        ("repeat", s.repeat.into()),
        ("blend_type", s.blend_type.as_str().into()),
        ("extrapolation", s.extrapolation.as_str().into()),
        ("blend_in", s.blend_in.into()),
        ("blend_out", s.blend_out.into()),
        ("use_auto_blend", s.use_auto_blend.into()),
        ("influence", s.influence.into()),
        ("use_animated_influence", s.use_animated_influence.into()),
        ("strip_time", s.strip_time.into()),
        ("use_animated_time", s.use_animated_time.into()),
        ("use_animated_time_cyclic", s.use_animated_time_cyclic.into()),
        ("use_reverse", s.use_reverse.into()),
        ("mute", s.mute.into()),
        ("use_sync_length", s.use_sync_length.into()),
        ("type", s.kind.as_str().into()),
    ];
    for (k, v) in v {
        if s.props.0.get(k).is_some_and(|x| *x != v) {
            s.props.0.insert(k, v);
        }
    }
}

/// Whether Blender's own simple evaluator takes a driver's expression (else Python runs it); `None` where no recorded
/// case decides.
fn simple_expression(expr: &str, names: &[&str]) -> Option<bool> {
    // Functions and the fewest and most arguments it takes (0: any count).
    const FUNCS: [(&str, usize, usize); 26] = [
        ("lerp", 3, 3), ("pow", 2, 2), ("min", 1, 0), ("max", 1, 0), ("clamp", 1, 3), ("smoothstep", 3, 3), ("log", 1, 2),
        ("atan2", 2, 2), ("fmod", 2, 2), ("abs", 1, 1), ("sqrt", 1, 1), ("exp", 1, 1), ("sin", 1, 1), ("cos", 1, 1),
        ("tan", 1, 1), ("asin", 1, 1), ("acos", 1, 1), ("atan", 1, 1), ("floor", 1, 1), ("ceil", 1, 1), ("trunc", 1, 1),
        ("round", 1, 1), ("int", 1, 1), ("degrees", 1, 1), ("radians", 1, 1), ("", 0, 0),
    ];
    let b = expr.as_bytes();
    let mut i = 0;
    let mut calls: Vec<(Option<&str>, usize, bool)> = Vec::new(); // open brackets: function, commas, anything inside
    let mut unknown = false;
    let mut before_operand = true;
    while i < b.len() {
        let c = b[i];
        let start = i;
        match c {
            b' ' | b'\t' => i += 1,
            b'0'..=b'9' | b'.' => {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.' || (matches!(b[i], b'+' | b'-') && matches!(b[i - 1], b'e' | b'E'))) {
                    i += 1;
                }
                if !before_operand || expr[start..i].parse::<f64>().is_err() {
                    return Some(false);
                }
                before_operand = false;
                calls.iter_mut().for_each(|c| c.2 = true);
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' | 0x80.. => {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] >= 0x80) {
                    i += 1;
                }
                let w = &expr[start..i];
                calls.iter_mut().for_each(|c| c.2 = true);
                match w {
                    "and" | "or" | "if" | "else" => before_operand = true,
                    "not" => {}
                    _ if expr[i..].trim_start().starts_with('(') => {
                        if !FUNCS.iter().any(|f| f.0 == w) {
                            return Some(false);
                        }
                        i += expr[i..].find('(').unwrap_or(0) + 1;
                        calls.push((Some(w), 0, false));
                        before_operand = true;
                    }
                    _ if names.contains(&w) || matches!(w, "frame" | "pi" | "True" | "False") => before_operand = false,
                    _ => return Some(false),
                }
            }
            b'(' => {
                calls.iter_mut().for_each(|c| c.2 = true);
                calls.push((None, 0, false));
                i += 1;
            }
            b')' => {
                let (f, commas, any) = calls.pop()?;
                i += 1;
                before_operand = false;
                let n = if any { commas + 1 } else { 0 };
                match f.and_then(|f| FUNCS.iter().find(|x| x.0 == f)) {
                    Some(&(name, lo, hi)) => {
                        if n < lo.max(1) {
                            return Some(false);
                        }
                        unknown |= hi > 0 && (n > hi || (name == "clamp" && n == 2));
                    }
                    None if commas > 0 => unknown = true,
                    None => {}
                }
            }
            b',' => {
                let top = calls.last_mut()?;
                top.1 += 1;
                i += 1;
                before_operand = true;
            }
            b'*' | b'/' if b.get(i + 1) == Some(&c) => return Some(false),
            b'+' | b'-' | b'*' | b'/' => {
                i += 1;
                before_operand = true;
            }
            b'<' | b'>' | b'=' | b'!' => {
                i += if b.get(i + 1) == Some(&b'=') { 2 } else { 1 };
                before_operand = true;
            }
            _ => return Some(false),
        }
    }
    if !calls.is_empty() || before_operand {
        return Some(false);
    }
    if unknown { None } else { Some(true) }
}

/// The kind of a stored value's owner.
pub(crate) fn data_unit(d: Data) -> Option<(Option<Kind>, Option<u32>)> {
    Some(match d {
        Data::Object(i) => (Some(Kind::Object), Some(i.slot)),
        Data::Armature(i) => (Some(Kind::Armature), Some(i.slot)),
        Data::Mesh(i) => (Some(Kind::Mesh), Some(i.slot)),
        Data::Keys(i) => (Some(Kind::ShapeKeys), Some(i.slot)),
        Data::Curve(i) => (Some(Kind::Curve), Some(i.slot)),
        Data::Camera(i) => (Some(Kind::Camera), Some(i.slot)),
        Data::Light(i) => (Some(Kind::Light), Some(i.slot)),
        Data::Scene => (None, None),
        Data::Material(_) | Data::NodeTree(_) | Data::World(_) | Data::WorldTree(_) | Data::Group(_) => return None,
    })
}
