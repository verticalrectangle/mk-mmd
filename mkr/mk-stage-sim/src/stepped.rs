//! stepped: the cast on twos (docs/design.md: Stepped motion). `[[stepped]] = {from, to, cast, fps = 12}` holds each named
//! member's whole motion for 1 / fps s at a time over its window: every animated object under the member's root (the root,
//! the armature and its bones, the hands' goals, the morphs' placeholder) and the shape keys of its meshes keep the pose of
//! the window's last step ([`mk_build::stepped`]) until the next one, keyed CONSTANT from half a frame before each step so
//! no frame's shutter spans a step, while the cameras keep every frame. A VMD playing on an NLA strip (the motion stage's)
//! is held through the strip's own clock (Animated Strip Time, keyed to play as it did).
//!
//! It runs after everything that keys the cast (pose, motion, perform, keys, sim, folds), so the hair steps with her, and
//! so does the strap of what she wears (its band plays from a point cache: the cache's own clock is held); a curve with
//! modifiers (none of mk's own) is left as it is and counted. The rule of a hold is [`mkr_rig::held`]'s.

use anyhow::{Result, anyhow};
use mk_base::pyjson::Repr;
use mk_build::stepped::{Window, normalize};
use mk_ctx::{Ctx, Member, Report, Side};
use mk_scene::{Data, FCurveId, Interp, KeyOptions, ObjectId, OwnKeys, Scene, StripId};
use mkr_rig::fcurve::{Extrapolation, ValueKind};
use mkr_rig::handles::Smoothing;
use mkr_rig::held::{self, Scratch, Setting};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashSet;

/// A curve and the windows it steps in (places in the list given with it).
pub(crate) struct Hold {
    pub curve: FCurveId,
    pub windows: Vec<usize>,
}

/// An object and all under it.
fn under(sc: &mut Scene, root: ObjectId) -> Vec<ObjectId> {
    let mut out = vec![root];
    let mut at = 0;
    while at < out.len() {
        let more = sc.children(out[at]);
        out.extend(more);
        at += 1;
    }
    out
}

/// An NLA strip's own time as its curve `strip_time` (Animated Strip Time), keyed to play as it did: its action's first
/// frame at its start, its last at its end, linear between (mk's motion strips neither repeat nor run backward).
fn clock(sc: &mut Scene, id: &StripId) -> Result<FCurveId> {
    let s = sc.strip(id).ok_or_else(|| anyhow!("no strip {}", id.name.repr()))?;
    let (animated, frames, values) = (s.use_animated_time, [s.frame_start, s.frame_end], [s.action_frame_start, s.action_frame_end]);
    if !animated {
        sc.edit_strip(id, |s| s.use_animated_time = true)?;
    }
    let c = sc.strip_curve(id, "strip_time").ok_or_else(|| anyhow!("strip {} has no clock", id.name.repr()))?;
    if !animated {
        sc.key_curve(c, &frames, &values, KeyOptions::interp(Interp::Linear))?;
    }
    Ok(c)
}

/// Every curve of the actions that move a member, and the clock of each NLA strip that plays under it (a VMD's bones and
/// morphs) with the windows that overlap the strip; with the windows that have `rides`, the curves of her goals that ride
/// something outside her (their own keys on what they ride: a hand let go drops off it on her steps; what they ride still
/// moves on every frame). `mine`: her windows, places in `all`.
fn curves(sc: &mut Scene, m: &Member, all: &[Window], mine: &[usize]) -> Result<Vec<Hold>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let hers = under(sc, m.root);
    let action = |sc: &Scene, d: Data, windows: &[usize], seen: &mut HashSet<_>, out: &mut Vec<Hold>| {
        if let Some(a) = sc.action_of(d).filter(|a| seen.insert(*a)) {
            out.extend(sc[a].fcurves.iter().map(|&c| Hold { curve: sc.curve_id(c), windows: windows.to_vec() }));
        }
    };
    for &ob in &hers {
        let keys = match sc.data(ob) {
            Some(Data::Mesh(me)) => sc[me].shape_keys.as_deref().and_then(|k| sc.find(k)).map(Data::Keys),
            _ => None,
        };
        for owner in [Some(Data::Object(ob)), keys].into_iter().flatten() {
            action(sc, owner, mine, &mut seen, &mut out);
            let tracks = sc.anim(owner).map_or(&[][..], |a| &a.nla_tracks);
            let strips: Vec<(StripId, Vec<usize>)> = tracks
                .iter()
                .flat_map(|t| &t.strips)
                .map(|s| {
                    let over = |w: &&usize| (all[**w].from as f64) < s.frame_end && all[**w].to as f64 > s.frame_start;
                    (StripId { owner, name: s.name.clone() }, mine.iter().filter(over).copied().collect())
                })
                .filter(|(_, over): &(_, Vec<usize>)| !over.is_empty())
                .collect();
            for (id, windows) in strips {
                out.push(Hold { curve: clock(sc, &id)?, windows });
            }
        }
    }
    let riding: Vec<usize> = mine.iter().copied().filter(|&w| all[w].rides).collect();
    if !riding.is_empty() {
        let hers: HashSet<ObjectId> = hers.into_iter().collect();
        for ik in [Side::L, Side::R].into_iter().filter_map(|s| m.ik[s]) {
            for goal in [ik.target, ik.pole].into_iter().filter(|g| !hers.contains(g)) {
                action(sc, goal.into(), &riding, &mut seen, &mut out);
            }
        }
    }
    Ok(out)
}

/// Who wears a `[[prop]]`.
fn wearer(spec: &mk_ctx::Table) -> Result<Option<&str>> {
    Ok(match spec.get("wear") {
        Some(Value::String(s)) if !s.is_empty() => Some(s),
        Some(Value::Object(t)) if !t.is_empty() => Some(t.get("cast").and_then(Value::as_str).ok_or_else(|| {
            anyhow!("prop {}: wear = {{...}} needs `cast` (who wears it)", spec.get("name").unwrap_or(&Value::Null).repr())
        })?),
        _ => None,
    })
}

/// The point caches of the straps a member wears (the sim stage's Mesh Cache modifiers), each as the curve of the cache
/// frame it shows, keyed to play as it did: the band then steps with its wearer instead of sliding on her between two of
/// her poses. A worn prop's strap is the object `<prop>_strap`.
fn strap_clocks(ctx: &mut Ctx, name: &str, windows: &[usize]) -> Result<Vec<Hold>> {
    let mut straps = Vec::new();
    for spec in ctx.entries("prop") {
        if wearer(spec)? == Some(name)
            && let Some(ob) = ctx.sc.find(&format!("{}_strap", spec.get("name").and_then(Value::as_str).unwrap_or("")))
        {
            straps.push(ob);
        }
    }
    let (first, last) = (ctx.start as f64, ctx.end as f64);
    let mut out = Vec::new();
    for ob in straps {
        let ob: ObjectId = ob;
        let Some(i) = ctx.sc[ob].modifiers.iter().position(|m| m.kind == "MESH_CACHE") else { continue };
        let mc = &mut ctx.sc.edit(ob).modifiers[i];
        mc.props.0.set("play_mode", "CUSTOM");
        mc.props.0.set("time_mode", "FRAME");
        let start = mc.props.0.get("frame_start").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let path = format!("modifiers[\"{}\"].eval_frame", mc.name);
        let curve = ctx.sc.key(ob, &path, 0, &[first, last], &[first - start, last - start], KeyOptions::interp(Interp::Linear))?;
        out.push(Hold { curve, windows: windows.to_vec() });
    }
    Ok(out)
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Got {
    Held,
    /// No keys, or baked samples.
    Empty,
    Modifiers,
}

impl Got {
    pub fn held(self) -> bool {
        self == Got::Held
    }
}

/// Holds every curve over its windows, on every core.
pub(crate) fn hold(sc: &mut Scene, todo: &[Hold], windows: &[Window]) -> Result<Vec<Got>> {
    let steps: Vec<Vec<f64>> = windows.iter().map(|w| w.steps.iter().map(|&s| s as f64).collect()).collect();
    let one = |s: &mut (Scratch, Vec<held::Window>), h: &Hold| -> Result<(Got, OwnKeys)> {
        let f = &sc[h.curve];
        let k = sc.key_slices(h.curve);
        if k.is_empty() || f.sampled {
            return Ok((Got::Empty, OwnKeys::default()));
        }
        if !f.modifiers.is_empty() {
            return Ok((Got::Modifiers, OwnKeys::default()));
        }
        let setting = Setting {
            extrapolation: Extrapolation::from_blender(&f.extrapolation)?,
            kind: ValueKind { discrete: f.discrete.unwrap_or(false), integer: f.integer.unwrap_or(false) },
            smoothing: Smoothing::from_blender(&f.auto_smoothing)?,
        };
        let keys = held::Keys { frame: k.frame, value: k.value, interp: k.interp, ext: k.ext.map(|e| (e.f32, e.u8)) };
        let over: Vec<held::Window> = h.windows.iter().map(|&w| held::Window { steps: &steps[w], to: windows[w].to as f64 }).collect();
        let rows = held::hold(keys, setting, &over, &mut s.0)?;
        let mut own = OwnKeys {
            frame: rows.iter().map(|k| k.co[0]).collect(),
            value: rows.iter().map(|k| k.co[1]).collect(),
            interp: rows.iter().map(|k| k.interp).collect(),
            ..OwnKeys::default()
        };
        if own.interp.iter().any(|&i| i > Interp::Linear as u8) {
            own.ext_f32 = rows.iter().map(|k| [k.left[0], k.left[1], k.right[0], k.right[1], k.back, k.amplitude, k.period]).collect();
            own.ext_u8 = rows.iter().map(|k| [k.handle_types[0], k.handle_types[1], k.easing]).collect();
        }
        Ok((Got::Held, own))
    };
    let held: Vec<(Got, OwnKeys)> = todo.par_iter().map_init(Default::default, one).collect::<Result<_>>()?;
    let mut out = Vec::with_capacity(held.len());
    for (h, (got, keys)) in todo.iter().zip(held) {
        if got == Got::Held {
            sc.put_exact(h.curve, keys);
        }
        out.push(got);
    }
    Ok(out)
}

/// The project's `[[stepped]]` windows, checked, in time order.
pub(crate) fn windows(ctx: &Ctx) -> Result<Vec<Window>> {
    let cast: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    match ctx.data.get("stepped") {
        Some(v) if !matches!(v.as_array(), Some(a) if a.is_empty()) => normalize(v, &cast, ctx.fps, ctx.frame0, Some(ctx.end)),
        _ => Ok(Vec::new()),
    }
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut report = Report::new();
    let windows = windows(ctx)?;
    if windows.is_empty() {
        return Ok(report);
    }
    let cast: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    // every member's curves, then her straps' clocks
    let mut todo = Vec::new();
    let mut parts = Vec::new();
    for name in cast {
        let mine: Vec<usize> = (0..windows.len()).filter(|&w| windows[w].cast.contains(&name)).collect();
        if mine.is_empty() {
            continue;
        }
        let first = todo.len();
        todo.extend(curves(&mut ctx.sc, ctx.cast.get(&name).expect("a name of the cast"), &windows, &mine)?);
        let straps = todo.len();
        todo.extend(strap_clocks(ctx, &name, &mine)?);
        parts.push((name, mine, first..straps, todo.len() - straps));
    }
    let got = hold(&mut ctx.sc, &todo, &windows)?;
    for (name, mine, hers, straps) in parts {
        let count = |g: Got| got[hers.clone()].iter().filter(|&&x| x == g).count();
        let (held, skipped) = (count(Got::Held), count(Got::Modifiers));
        let spans: Value = mine.iter().map(|&w| json!([windows[w].from, windows[w].to - 1])).collect();
        let poses: usize = mine.iter().map(|&w| windows[w].steps.len()).sum();
        ctx.log(format_args!("stepped {name} {} {poses} poses over {held} curves", spans.repr()));
        let mut said = json!({"windows": spans, "poses": poses, "curves": held});
        if straps > 0 {
            said["straps"] = straps.into();
        }
        if skipped > 0 {
            said["curves_with_modifiers"] = skipped.into();
        }
        report.insert(name, said);
    }
    Ok(report)
}
