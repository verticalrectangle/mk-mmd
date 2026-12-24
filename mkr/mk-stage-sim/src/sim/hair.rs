//! One level of a member's chains: what its solve reads, the colliders within its reach, the solver's input.

use super::sources::{Frame, Track, over, rest_frame, rows};
use anyhow::{Result, anyhow, bail};
use mk_base::np::interp1;
use mk_ctx::{Ctx, Table};
use mk_scene::{ObjectId, Scene};
use mk_base::rng::Rng;
use mkr_solve::geom::{ANCHOR_FREE, Chain, Chains, Item, Rig, Shapes, Solid, Source, V3, add, mul_v, norm, scale, sub};
use mkr_solve::strands_cpu::{REACH, SMOOTH};
use mkr_solve::strands_setup::{Input, Spec, UserParams, resolve_params};
use rayon::prelude::*;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// How far (m) another take moves what the hair hangs from and touches: nothing to see, enough that hair which touches anything
/// falls another way.
const NUDGE: f64 = 1e-9;

/// Metres a collider must stay beyond a pass's reach on every frame to be left out of it: the substeps between frames, and
/// a particle overshooting its length within one.
const REACH_SLACK: f64 = 0.5;

/// A member whose chains are solved.
pub struct Simulated {
    pub name: String,
    pub arm: ObjectId,
    pub arm_name: String,
    /// Her `[sim.<cast>]` table.
    pub spec: Table,
    pub families: Vec<String>,
    /// Her chains without branches, by the level they are solved on.
    pub levels: BTreeMap<usize, Vec<Chain>>,
    /// Her rig without chains, and without the bodies of the bones that are simulated (they move with the hair).
    pub rig: Rig,
    pub items: Vec<Item>,
    /// The first and the last frame she is simulated on.
    pub window: [i64; 2],
}

/// The chains of `families` without branches, each with its level: a chain that splits becomes a trunk along its deepest
/// branch (level 0) and branches hung from the bone they grow from (one level on); a trunk bone's segment ends at the head
/// of the next.
pub fn split_chains(rig: &Rig, branching: &[bool], families: &[String]) -> Result<BTreeMap<usize, Vec<Chain>>> {
    let mut out: BTreeMap<usize, Vec<Chain>> = BTreeMap::new();
    for (c, &branching) in rig.chains.iter().zip(branching).filter(|(c, _)| families.contains(&c.family)) {
        if !branching {
            out.entry(0).or_default().push(c.clone());
            continue;
        }
        let n = c.bones.len();
        let mut kids = vec![Vec::new(); n];
        for (i, &p) in c.parents.iter().enumerate().filter(|(_, p)| **p >= 0) {
            kids[p as usize].push(i);
        }
        let mut height = vec![1; n]; // parents come before their children
        for i in (0..n).rev() {
            height[i] = 1 + kids[i].iter().map(|&k| height[k]).max().unwrap_or(0);
        }
        let mut todo = std::collections::VecDeque::from([(0, c.anchor.clone(), 0)]);
        while let Some((start, anchor, level)) = todo.pop_front() {
            let (mut seq, mut at) = (vec![start], start);
            while let Some(&trunk) = kids[at].iter().max_by_key(|&&k| (height[k], std::cmp::Reverse(k))) {
                todo.extend(kids[at].iter().filter(|&&k| k != trunk).map(|&k| (k, c.bones[at].clone(), level + 1)));
                seq.push(trunk);
                at = trunk;
            }
            let head = |&i: &usize| {
                rig.bones.get(&c.bones[i]).map(|b| b.head).ok_or_else(|| anyhow!("the rig has no bone {:?}", c.bones[i]))
            };
            let mut ends = seq[1..].iter().map(head).collect::<Result<Vec<V3>>>()?;
            ends.push(c.ends[at]);
            out.entry(level).or_default().push(Chain {
                family: c.family.clone(),
                root: Some(c.bones[start].clone()),
                anchor,
                bones: seq.iter().map(|&i| c.bones[i].clone()).collect(),
                parents: (-1..seq.len() as i64 - 1).collect(),
                ends,
                body_radius: seq.iter().map(|&i| c.body_radius[i]).collect(),
                ties: Vec::new(),
            });
        }
    }
    Ok(out)
}

pub struct Pass<'a> {
    pub of: &'a Simulated,
    /// The member's place among the simulated.
    pub member: usize,
    pub level: usize,
    rig: Rig,
    pub chains: Chains,
    /// How many shapes there are, near and far: the solver's smoothing counts them all.
    total: usize,
    /// Every source it may read: its anchors, its model's bodies, the colliders'.
    pub reads: Vec<Source>,
}

impl<'a> Pass<'a> {
    pub fn new(member: usize, of: &'a Simulated, level: usize) -> Result<Pass<'a>> {
        let rig = Rig { chains: of.levels[&level].clone(), ..of.rig.clone() };
        let chains = Chains::new(&rig, Some(&of.families))?;
        let mut p = Pass { of, member, level, rig, chains, total: 0, reads: Vec::new() };
        let own = p.shapes(&[]);
        let solid = || of.items.iter().filter(|it| !matches!(it.solid, Solid::Floor { .. }));
        p.total = own.items.len() + solid().count();
        let mut reads = own.sources;
        let mut seen: HashSet<Source> = reads.iter().cloned().collect();
        reads.extend(solid().map(|it| &it.source).filter(|s| seen.insert((*s).clone())).cloned());
        p.reads = reads;
        Ok(p)
    }

    pub fn tag(&self) -> String {
        format!("{}-L{}", self.of.name, self.level)
    }

    fn anchors(&self) -> BTreeSet<&str> {
        self.chains.anchor.iter().map(String::as_str).collect()
    }

    /// The solver's shapes with these colliders: the anchors' sources first, the model's bodies, then the colliders.
    fn shapes(&self, items: &[&Item]) -> Shapes {
        let mut s = Shapes::default();
        for a in self.anchors() {
            s.src(&("bone".into(), self.of.arm_name.clone(), a.into()));
        }
        let own: BTreeSet<&str> = self.chains.bones.iter().map(String::as_str).collect();
        s.add_model(&self.rig.bodies, &self.of.arm_name, &own);
        items.iter().for_each(|it| s.add_item(it));
        s
    }

    /// The colliders that come within the solver's reach of the chains on some frame, and the floor. A particle stays
    /// within its chain's length of the chain's root, and the root within its rest distance of its anchor; the solver
    /// gathers a shape whose bounding sphere comes within `SMOOTH ln(count + 1) + REACH` of a segment (count: every shape)
    /// and tries only nearer pushes. A shape that stays farther than that, half the longest segment, the largest particle
    /// and [`REACH_SLACK`] from every anchor's reach is never gathered. Settings the solver refuses keep every one.
    fn near(&self, sc: &Scene, tracks: &HashMap<Source, Track>, root: &Frame, params: &UserParams) -> Result<Vec<&'a Item>> {
        let ch = &self.chains;
        let mut largest = 0.0f64;
        for (r, f) in ch.radius.iter().zip(&ch.family) {
            let Ok(p) = resolve_params(f, params) else { return Ok(self.of.items.iter().collect()) };
            largest = largest.max((r * p.radius).min(p.radius_max));
        }
        let segment = ch.head.iter().zip(&ch.end).map(|(a, b)| norm(sub(*b, *a))).fold(0.0, f64::max);
        let cut = SMOOTH * (self.total as f64 + 1.0).ln() + 1e-6 + REACH + 0.5 * segment + largest + REACH_SLACK;
        let mut top: Vec<usize> = (0..ch.len()).collect(); // parents come before their children
        for i in 0..ch.len() {
            if ch.parent[i] >= 0 {
                top[i] = top[ch.parent[i] as usize];
            }
        }
        let mut anchors: Vec<(&[V3], f64)> = Vec::new();
        for a in self.anchors() {
            let place = over(root, &rest_frame(sc, self.of.arm, a)?).1;
            let far = |i: usize| norm(sub(add(mul_v(&root.0, ch.head[top[i]]), root.1), place)) + ch.arc[i];
            let reach = (0..ch.len()).filter(|&i| ch.anchor[i] == a).map(far).fold(0.0, f64::max);
            anchors.push((&tracks[&("bone".into(), self.of.arm_name.clone(), a.into())].pos, reach));
        }
        let near = |it: &&Item| {
            let Some((centre, radius)) = bounds(&it.solid) else { return true };
            let t = &tracks[&it.source];
            t.pos.iter().zip(&t.rot).enumerate().any(|(f, (p, r))| {
                let c = add(*p, mul_v(r, centre));
                anchors.iter().any(|(at, reach)| norm(sub(c, at[f])) - reach - radius <= cut)
            })
        };
        Ok(self.of.items.par_iter().filter(near).collect())
    }

    /// The solver's input, and how many colliders are near. `root`: her armature's frame on the build's first frame.
    pub fn input(&self, ctx: &Ctx, tracks: &HashMap<Source, Track>, root: &Frame) -> Result<(Input, usize)> {
        let (sc, spec, name, ch) = (&ctx.sc, &self.of.spec, &self.of.name, &self.chains);
        let [start, end] = self.of.window;
        let frames = (end - start + 1) as usize;
        let params: Option<UserParams> = match spec.get("params") {
            Some(v) if !v.is_null() => Some(serde_json::from_value(v.clone()).map_err(|e| anyhow!("sim.{name}: params: {e}"))?),
            _ => None,
        };
        let near = self.near(sc, tracks, root, params.as_ref().unwrap_or(&UserParams::new()))?;
        let sources = self.shapes(&near).sources;
        let number = |key: &str, default: f64| -> Result<f64> {
            spec.get(key).map_or(Ok(default), |v| v.as_f64().ok_or_else(|| anyhow!("sim.{name}: {key} = {v}: expected a number")))
        };
        let rest = sources
            .iter()
            .map(|s| match s.0.as_str() {
                "bone" => Ok(over(root, &rest_frame(sc, sc.get(&s.1)?, &s.2)?)),
                _ => Ok((mkr_solve::geom::EYE, [0.0; 3])),
            })
            .collect::<Result<Vec<Frame>>>()?;
        let mut wind = spec.get("wind").and_then(Value::as_object).cloned().unwrap_or_default();
        let carrier = match wind.remove("carrier") {
            Some(Value::String(c)) if !c.is_empty() => {
                let v = ctx.vehicles.get(&c).ok_or_else(|| anyhow!("sim.{name}: wind carrier '{c}' is not a vehicle"))?;
                let pos = &v.pos[(start - ctx.start) as usize..][..frames];
                Some(gradient(&pos.iter().map(|p| p.to_array()).collect::<Vec<_>>(), ctx.fps))
            }
            _ => None,
        };
        let first = ctx.time(start as f64); // the solver's clock: seconds from the first frame
        for key in ["speed", "direction"] {
            shift_keys(&mut wind, key, first).ok_or_else(|| {
                anyhow!("sim.{name}.wind.{key}: keys are [[t, ...], ...] on clip seconds")
            })?;
        }
        let gravity = spec.get("gravity").filter(|v| !v.is_null()).map(|v| gravity(v, ctx, self.of.window, name)).transpose()?;
        let used: Vec<&Track> = sources.iter().map(|s| &tracks[s]).collect();
        let mut src_pos = rows(&used, frames, |t| &t.pos);
        nudge(&mut src_pos, take(name, spec)?);
        let world = |p: &V3| add(mul_v(&root.0, *p), root.1);
        let input = Input {
            head: ch.head.iter().map(world).collect(),
            end: ch.end.iter().map(world).collect(),
            bone_rest: ch.bones.iter().map(|b| Ok(over(root, &rest_frame(sc, self.of.arm, b)?).0)).collect::<Result<_>>()?,
            src_pos,
            src_quat: rows(&used, frames, |t| &t.quat),
            rest_rot: rest.iter().map(|r| r.0).collect(),
            rest_pos: rest.iter().map(|r| r.1).collect(),
            carrier,
            gravity,
            spec: Spec {
                rig: self.rig.clone(),
                families: Some(self.of.families.clone()),
                armature: self.of.arm_name.clone(),
                frames: [start, end],
                fps: ctx.fps,
                substeps: number("substeps", 10.0)? as usize,
                settle_s: number("settle_s", 1.5)?,
                sources,
                model_bodies: true,
                colliders: near.iter().map(|&it| it.clone()).collect(),
                params,
                wind: (!wind.is_empty()).then_some(wind),
                use_masks: spec.get("use_masks").and_then(Value::as_bool).unwrap_or(false),
                anchor_free: number("anchor_free", ANCHOR_FREE)?,
                // the clip: a still's frame and the two before it; from the scene's first frame when `[scene] start` is
                // after frame0
                window: Some([start.max(ctx.frame0.min(end - 2)), end]),
                engine: "auto".into(),
                loop_frame: loop_frame(ctx, name, spec)?,
                shapes_total: Some(self.total as i64),
            },
        };
        Ok((input, near.len()))
    }
}

/// Which of the equally likely falls of the hair the table asks for; 0: the plain one.
fn take(name: &str, spec: &Map<String, Value>) -> Result<u64> {
    let Some(v) = spec.get("take") else { return Ok(0) };
    v.as_u64().ok_or_else(|| anyhow!("sim.{name}: take = {v}: expected a whole number from 0"))
}

/// Moves every place by up to [`NUDGE`] along each axis, by numbers drawn from `take`; 0 leaves them as they are.
fn nudge(places: &mut [V3], take: u64) {
    if take > 0 {
        let by = Rng::new(take).uniform_rows::<3>(-NUDGE, NUDGE, places.len());
        places.iter_mut().zip(by).for_each(|(p, d)| *p = add(*p, d));
    }
}

/// A collider's bounding sphere in its source's frame; None for the floor.
fn bounds(s: &Solid) -> Option<(V3, f64)> {
    let centre = |m: &[[f64; 4]; 4]| [m[0][3], m[1][3], m[2][3]];
    Some(match s {
        Solid::Sphere { c, R } => (*c, *R),
        Solid::Capsule { a, b, R } => (scale(add(*a, *b), 0.5), R + 0.5 * norm(sub(*b, *a))),
        Solid::Box { M, half, .. } => (centre(M), norm(*half)),
        Solid::Cylinder { M, R, hh, .. } => (centre(M), R.hypot(*hh)),
        Solid::Floor { .. } => return None,
    })
}

/// How fast a place moves on each frame (m/s): half the step over its neighbours, the step itself at both ends.
fn gradient(p: &[V3], fps: f64) -> Vec<V3> {
    let last = p.len().saturating_sub(1);
    (0..p.len())
        .map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(last));
            scale(sub(p[b], p[a]), fps / (b - a).max(1) as f64)
        })
        .collect()
}

/// Puts a wind's `[[t, v...], ...]` keys on the solver's clock; None when they are no such keys.
pub fn shift_keys(wind: &mut Map<String, Value>, key: &str, first: f64) -> Option<()> {
    if let Some(Value::Array(keys)) = wind.get_mut(key)
        && keys.first().is_some_and(Value::is_array)
    {
        for k in keys {
            let k = k.as_array_mut()?;
            if !k.iter().all(Value::is_number) {
                return None;
            }
            let t = k.first()?.as_f64()?;
            k[0] = (t - first).into();
        }
    }
    Some(())
}

/// `gravity = [[t, scale], ...]` (clip seconds; 1 is the world's gravity, 0 none; held outside its keys) on every frame.
fn gravity(keys: &Value, ctx: &Ctx, [start, end]: [i64; 2], name: &str) -> Result<Vec<f64>> {
    let pair = |k: &Value| match k.as_array()?.as_slice() {
        [t, g] => Some((t.as_f64()?, g.as_f64()?)),
        _ => None,
    };
    let Some(mut keys) = keys.as_array().and_then(|k| k.iter().map(pair).collect::<Option<Vec<_>>>()) else {
        bail!("sim.{name}: gravity is [[t, scale], ...] (clip seconds, 1 = the world's gravity)")
    };
    if keys.is_empty() {
        bail!("sim.{name}: gravity has no keys");
    }
    keys.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let (t, g): (Vec<f64>, Vec<f64>) = keys.into_iter().unzip();
    Ok((start..=end).map(|f| interp1(ctx.time(f as f64), &t, &g)).collect())
}

/// `loop`: the frame before clip time 0, where the second run starts from the clip's end.
fn loop_frame(ctx: &Ctx, name: &str, spec: &Table) -> Result<Option<i64>> {
    match spec.get("loop") {
        None | Some(Value::Bool(false)) => Ok(None),
        Some(Value::Bool(true)) if ctx.frame0 - 1 < ctx.start => bail!(
            "sim.{name}.loop: the clip needs a pre-roll (a frame before clip time 0 to start the second run on): give [scene] \
             start a frame before [project] frame0"
        ),
        Some(Value::Bool(true)) => Ok(Some(ctx.frame0 - 1)),
        Some(_) => bail!("sim.{name}.loop: true or false (true: the clip loops, frame 0 goes on from the last frame)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_take_is_the_same_everywhere_and_none_changes_nothing() {
        let still = vec![[1.0, -2.0, 0.5]; 3];
        let of = |take| {
            let mut p = still.clone();
            nudge(&mut p, take);
            p
        };
        assert_eq!(of(0), still);
        assert_eq!(of(7), of(7));
        assert!(of(7) != of(8) && of(7) != still);
        assert!(of(7).iter().zip(&still).all(|(a, b)| norm(sub(*a, *b)) < 2e-9));
    }
}
