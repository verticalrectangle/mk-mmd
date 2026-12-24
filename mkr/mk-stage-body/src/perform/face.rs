//! Her face, and the flicks of her ears and tail: blinks and lids, expressions, lip sync, twitches.

use super::clock::{Clock, smooth};
use super::Gaze;
use crate::read::{float, given, need, num, tables};
use anyhow::{Result, anyhow, bail};
use mk_base::pyjson::Repr;
use mk_base::xf::{Quaternion, Vector3};
use mk_build::perform::tables::mouth_windows;
use mk_build::perform::{self as pf, Blinks};
use mk_base::families;
use mk_build::{lipsync, stepped};
use mk_ctx::keys::{How, key_bone_quats, key_morph};
use mk_ctx::rig::{morph_holders, pmx_name, resolve_bone, rest};
use mk_ctx::{Ctx, Member, Table};
use mk_scene::ObjectId;
use serde_json::{Value, json};

/// s: a move's hold on the mouth comes in and goes over this.
const MOUTH_EASE: f64 = 0.08;

/// The model's own name of a semantic morph.
fn morph<'a>(m: &'a Member, name: &'a str) -> &'a str {
    m.rig.as_ref().and_then(|r| r.get("morphs")?.get(name)?.as_str()).unwrap_or(name)
}

/// The keys [[t, value], ...] in order.
fn pairs(v: &Value) -> Result<Vec<(f64, f64)>> {
    let bad = || anyhow!("{}: expected [[t, value], ...]", v.repr());
    let mut out = Vec::new();
    for k in v.as_array().ok_or_else(bad)? {
        match k.as_array().map(Vec::as_slice) {
            Some([t, x]) => out.push((float(t)?, float(x)?)),
            _ => return Err(bad()),
        }
    }
    out.sort_by(|a: &(f64, f64), b| a.partial_cmp(b).expect("a number"));
    Ok(out)
}

pub fn face(ctx: &mut Ctx, m: &Member, spec: &Table, clock: &Clock, gaze: &Gaze, info: &mut Table) -> Result<()> {
    let name = &m.name;
    let holders = morph_holders(&mut ctx.sc, m.arm); // the meshes, or the bound sliders' placeholder
    let empty = Table::new();
    let blink = spec.get("blink").and_then(Value::as_object).unwrap_or(&empty);
    let how = Blinks {
        per_min: num(blink, "per_min", 15.0)?,
        seed: num(blink, "seed", 0.0)? as i64,
        dur: num(blink, "dur", pf::BLINK_S)?,
        ..Default::default()
    };
    let mut extra = Vec::new();
    for e in blink.get("extra").and_then(Value::as_array).into_iter().flatten() {
        match e.as_array().map(Vec::as_slice) {
            Some([t, d]) => extra.push((float(t)?, float(d)?)),
            _ => bail!("perform.{name}.blink: extra = [[t, dur], ...], got {}", e.repr()),
        }
    }
    extra.extend(gaze.blinks.iter().map(|t| (*t, how.dur)));
    let blinks = pf::blink_schedule(clock.ts[0], clock.ts[clock.len() - 1], &how, &extra, &[]);
    let floor = pf::lids_floor(&clock.ts, spec.get("lids").unwrap_or(&json!(0.0))).map_err(|e| anyhow!("perform.{name}.lids: {e}"))?;
    let mut shut = pf::blink_curve(&clock.ts, &blinks);
    for (i, v) in shut.iter_mut().enumerate() {
        *v = v.max(floor[i] * gaze.lids(i) * clock.settle[i]);
    }
    info.insert("blinks".into(), blinks.len().into());
    let own = morph(m, "blink");
    let keyed = key_morph(&mut ctx.sc, &holders, own, &clock.frames, &shut, How::LINEAR)?;
    info.insert("blink_morph".into(), if keyed > 0 { own.into() } else { Value::Null });
    if keyed == 0 {
        ctx.log(format_args!("perform {name}: no blink morph ({own}) on the model"));
    }
    for ex in tables(spec, "expressions") {
        let told = ex.get("morph").and_then(Value::as_str).ok_or_else(|| anyhow!("perform.{name}: an expression without `morph`"))?;
        let own = morph(m, told);
        let keys = pairs(ex.get("keys").unwrap_or(&Value::Null))?;
        if key_points(ctx, &holders, own, &keys)? == 0 {
            bail!("perform.{name}: morph {} ({own}) is not on the model", told.repr());
        }
    }
    if let Some(s) = given(spec, "sing") {
        let s = s.as_object().ok_or_else(|| anyhow!("perform.{name}.sing: expected a table"))?;
        sing(ctx, m, spec, s, clock, &holders, info)?;
    }
    twitch(ctx, m, spec)
}

/// Keys a morph on the times of its own keys, eased between.
fn key_points(ctx: &mut Ctx, holders: &[ObjectId], own: &str, keys: &[(f64, f64)]) -> Result<usize> {
    let (frames, values): (Vec<f64>, Vec<f64>) = keys.iter().map(|(t, v)| (ctx.frame(*t), *v)).unzip();
    key_morph(&mut ctx.sc, holders, own, &frames, &values, How::BEZIER)
}

fn sing(ctx: &mut Ctx, m: &Member, spec: &Table, s: &Table, clock: &Clock, holders: &[ObjectId], info: &mut Table) -> Result<()> {
    let at = format!("perform.{}.sing", m.name);
    let timeline = ctx.timeline(s, &at)?;
    let wrong = |e: anyhow::Error| anyhow!("{at}: {e}");
    let steps = lipsync::steps_of(s.get("steps")).map_err(wrong)?;
    let mut windows = Vec::new();
    if steps.is_some()
        && let Some(entries) = ctx.data.get("stepped")
    {
        let cast: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
        windows = stepped::normalize(entries, &cast, ctx.fps, ctx.frame0, Some(ctx.end)).map_err(wrong)?;
        windows.retain(|w| w.cast.contains(&m.name));
    }
    let windows: Vec<&stepped::Window> = windows.iter().collect();
    if let Some(steps) = &steps {
        lipsync::step_windows(steps, &windows, ctx.fps, ctx.frame0).map_err(wrong)?;
    }
    let how = lipsync::Sing {
        lines: s.get("lines"),
        words: s.get("words"),
        mouth: num(s, "mouth", 0.8)?,
        fps: Some(ctx.fps),
        voice: s.get("voice").and_then(Value::as_str).unwrap_or("en-gb"),
        offset: num(s, "lead", -0.03)?,
        hold: lipsync::hold_of(s.get("hold")).map_err(wrong)?,
        steps: steps.is_some().then_some(&windows[..]),
        ends: s.get("ends"),
        open: lipsync::open_of(s.get("open")).map_err(wrong)?,
        frame0: ctx.frame0,
        ..Default::default()
    };
    let mouth = lipsync::keyframes(&timeline, &how).map_err(wrong)?;
    let spans = mouth_windows(spec.get("mouth"), &m.name)?;
    let mut done = 0;
    for (vowel, keys) in lipsync::VOWELS.iter().zip(&mouth).filter(|(_, k)| !k.is_empty()) {
        let own = morph(m, vowel);
        let keyed = if spans.is_empty() {
            key_points(ctx, holders, own, keys)?
        } else {
            // a move has the mouth there (a yawn, a bite): it wins
            let v = mouth_blend(m, spec, own, keys, &spans, clock)?;
            key_morph(&mut ctx.sc, holders, own, &clock.frames, &v, How::LINEAR)?
        };
        done += usize::from(keyed > 0);
    }
    info.insert("sing_morphs".into(), done.into());
    info.insert("sing_keys".into(), mouth.iter().map(Vec::len).sum::<usize>().into());
    Ok(())
}

/// A vowel morph's values on every frame: its lip sync `keys`, giving way inside `spans` to what the member's expressions key
/// on the same morph there.
fn mouth_blend(m: &Member, spec: &Table, own: &str, keys: &[(f64, f64)], spans: &[(f64, f64)], clock: &Clock) -> Result<Vec<f64>> {
    let mut keys = keys.to_vec();
    keys.sort_by(|a, b| a.partial_cmp(b).expect("a number"));
    let (t, v): (Vec<f64>, Vec<f64>) = keys.into_iter().unzip();
    let mut ours = Vec::new();
    for ex in tables(spec, "expressions") {
        if ex.get("morph").and_then(Value::as_str).is_some_and(|n| morph(m, n) == own) {
            ours.extend(pairs(ex.get("keys").unwrap_or(&Value::Null))?);
        }
    }
    ours.sort_by(|a, b| a.partial_cmp(b).expect("a number"));
    let ours = pf::eased_keys(&clock.ts, &json!(ours))?;
    let last = t.len() - 1;
    Ok(clock
        .ts
        .iter()
        .zip(&ours)
        .map(|(&at, ours)| {
            let hold = |(a, b): &(f64, f64)| smooth((at - (a - MOUTH_EASE)) / MOUTH_EASE) * (1.0 - smooth((at - b) / MOUTH_EASE));
            let w = spans.iter().map(hold).fold(0.0, f64::max);
            let lip = if at < t[0] || at > t[last] { 0.0 } else { mk_base::np::interp1(at, &t, &v) };
            lip * (1.0 - w) + ours * w
        })
        .collect())
}

/// Quick flicks of ears, tails, a head: bone-local rotations about an axis of the armature's.
fn twitch(ctx: &mut Ctx, m: &Member, spec: &Table) -> Result<()> {
    let mut done: Vec<String> = Vec::new();
    for t in tables(spec, "twitch") {
        let bones = match given(t, "family").and_then(Value::as_str) {
            Some(f) => roots_of(ctx, m, f)?,
            None => {
                let names = t.get("bones").and_then(Value::as_array);
                let names = names.ok_or_else(|| anyhow!("perform.{}: a twitch names its `bones` or a `family`", m.name))?;
                let own = |b: &Value| resolve_bone(&ctx.sc, m.arm, &m.bones, b.as_str().unwrap_or(""));
                names.iter().map(own).collect::<Result<_>>()?
            }
        };
        let (t0, dur, deg) = (need(t, "t")?, num(t, "dur", 0.22)?, num(t, "deg", 14.0)?.to_radians());
        let axis = t.get("axis").map_or(Ok(glam::DVec3::X), crate::read::point)?;
        let axis = Vector3::from(axis).normalized();
        let hold = num(t, "hold", 0.0)?;
        // held: out a tenth past, settled, held, home past rest
        let (times, way): (Vec<f64>, &[f64]) = if hold > 0.0 {
            let on = t0 + dur * 0.4;
            let back = t0 + hold;
            (vec![t0 - 0.02, t0 + dur * 0.25, on, on + hold, back + dur * 0.8, back + dur], &[0.0, 1.1, 1.0, 1.0, -0.15, 0.0])
        } else {
            (vec![t0 - 0.02, t0 + dur * 0.25, t0 + dur * 0.55, t0 + dur], &[0.0, 1.0, -0.25, 0.0])
        };
        let frames: Vec<f64> = times.iter().map(|t| ctx.frame(*t)).collect();
        for b in bones {
            let turn = rest(&ctx.sc, m.arm, &b)?.to_3x3().normalized();
            let own = turn.inverted().ok_or_else(|| anyhow!("{}: bone {} is flat", m.name, b.repr()))? * axis;
            let own = own.normalized();
            let q: Vec<Quaternion> = way.iter().map(|a| Quaternion::from_axis_angle(own, deg * a)).collect();
            key_bone_quats(&mut ctx.sc, m.arm, &b, &frames, &q, How::BEZIER.merged())?;
            done.push(b);
        }
    }
    // the sim keeps the flick on a bone it simulates
    ctx.cast.get_mut(&m.name).expect("a member").twitched.extend(done);
    Ok(())
}

/// The bones of a family whose parents are of another: her ears' roots.
fn roots_of(ctx: &Ctx, m: &Member, family: &str) -> Result<Vec<String>> {
    let of = |b: &mk_scene::PoseBone| {
        // the Japanese name only after the bone's own said nothing
        let own = families::classify([b.name.as_str()]);
        if own == "other" { families::classify([b.name.as_str(), pmx_name(b)]) } else { own }
    };
    let pose = ctx.sc[m.arm].pose.as_ref().map_or(&[][..], |p| &p.bones);
    let ours: Vec<&str> = pose.iter().filter(|b| of(b) == family).map(|b| b.name.as_str()).collect();
    let data = &ctx.sc[ctx.sc.armature_of(m.arm)?];
    let top = |b: &&str| {
        let parent = data.bones.iter().find(|d| d.name == **b).and_then(|d| d.parent.as_deref());
        parent.is_none_or(|p| !ours.contains(&p))
    };
    Ok(ours.iter().filter(|b| top(b)).map(|b| (*b).to_owned()).collect())
}
