//! marionette: the threads of a cast member on a `library:marionette` prop (docs/design.md: Marionettes; the maths is
//! [`mk_build::marionette`]), after stepped, once everything is keyed. The perform stage has put the control over her and tied
//! the threads' ends to her ([`mk_stage_body::perform::marionette`]); here the threads are drawn from where the anchors on the
//! bars and the ends on her are on every frame: a stepped member's threads step with her, and the bars are held on her steps.
//!
//! - On a control: each thread straight while it is pulled, sagging when she comes closer, parted at a cut (the piece on the
//!   control yanked up out of sight, the piece on her falling limp).
//! - In the world (`lie`, `float`, `land`...): the same while she lies, flies and falls.
//! - Set free, or with tails and no control: the pieces on her are ropes; her fist gathers them, scissors cut them.

use crate::sim::sources::unscaled;
use crate::stepped::{Hold, hold, windows};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, from_toml};
use mk_base::xf::{Euler, EulerOrder, Matrix4, Vector3};
use mk_build::marionette::ropes::{self, HandBones, Scissors, ScissorsKeys, Seen, Weather};
use mk_build::marionette::tails::{Air, RADIUS, RIPPLE};
use mk_build::marionette::threads::{self as th, Drawing, ENDS, Her, Moves, Thread};
use mk_build::marionette::{Over, PARTS, Part, Plan, Wind, cross_plan};
use mk_build::maths::eased_keys;
use mk_build::stepped::Window;
use mk_ctx::keys::{How, continuous, key_prop, key_vec};
use mk_ctx::prop::vec3;
use mk_ctx::rig::bone;
use mk_ctx::{Ctx, Member, Prop, Report, Side, Table};
use mk_scene::{Data, KeyWrite, ObjectId, Request, Sample, Scene, Then};
use mk_stage_body::perform::marionette::{Aiming, Settled, anchor, bar, card, frame_of, read, tie};
use mkr_solve::geom::{M3, Rig, Shape, Shapes, V3};
use mkr_solve::wind::Wind as Blown;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeSet;

/// One member's threads being drawn.
struct Puppet {
    m: Member,
    plan: Plan,
    prop: Prop,
    /// The frames they are drawn on, their clip seconds.
    frames: Vec<f64>,
    ts: Vec<f64>,
    /// Points a thread, its radius.
    drawing: Drawing,
}

fn wide(v: Vector3) -> DVec3 {
    v.into()
}

fn inverse(m: Matrix4) -> Result<Matrix4> {
    m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

/// Where the sampled objects are on every frame.
fn places(got: &Sample, obs: &[ObjectId; 6]) -> Result<Vec<[DVec3; 6]>> {
    let mut out = vec![[DVec3::ZERO; 6]; got.frames.len()];
    for (j, o) in obs.iter().enumerate() {
        out.iter_mut().zip(got.matrix_world(*o)?).for_each(|(p, m)| p[j] = wide(m.translation()));
    }
    Ok(out)
}

fn six(of: impl Fn(Part) -> Result<ObjectId>) -> Result<[ObjectId; 6]> {
    let all = PARTS.into_iter().map(of).collect::<Result<Vec<_>>>()?;
    Ok(all.try_into().expect("six parts"))
}

/// A bone's head in the world on every frame.
fn heads(got: &Sample, m: &Member, name: &str) -> Result<Vec<DVec3>> {
    let b = got.bones(m.arm)?;
    let (n, c) = (b.names.len(), b.index(name)?);
    let world = got.matrix_world(m.arm)?.iter().enumerate();
    Ok(world.map(|(f, w)| wide(*w * Vector3::from(b.head[f * n + c]))).collect())
}

/// Her body's axes on every frame.
fn axes(got: &Sample, m: &Member) -> Result<Vec<DMat3>> {
    Ok(got.matrix_world(m.arm)?.iter().map(|w| w.to_3x3().normalized().into()).collect())
}

/// The frames she is drawn in: `[[cast]] shows`, from the frame of `from` up to the frame of `to`; every one without it.
fn shown(ctx: &Ctx, m: &Member, frames: &[f64]) -> Option<Vec<bool>> {
    let spans: Vec<(f64, f64)> = m
        .spec
        .get("shows")?
        .as_array()?
        .iter()
        .filter_map(|s| Some((np::rint(ctx.frame(s[0].as_f64()?)), np::rint(ctx.frame(s[1].as_f64()?)))))
        .collect();
    (!spans.is_empty()).then(|| frames.iter().map(|f| spans.iter().any(|(a, b)| a <= f && f < b)).collect())
}

/// The last frame she is drawn on, as far as her threads go.
fn last(ctx: &Ctx, m: &Member) -> i64 {
    let spans = m.spec.get("shows").and_then(Value::as_array).into_iter().flatten();
    let end = spans.filter_map(|s| s[1].as_f64()).fold(f64::NEG_INFINITY, f64::max);
    if end.is_finite() { ctx.end.min(ctx.frame(end).ceil() as i64) } else { ctx.end }
}

impl Puppet {
    fn of(&self, kind: &str, part: Part) -> String {
        format!("{}_{kind}_{}", self.prop.name, part.name())
    }

    fn thread(&self, sc: &Scene, kind: &str, part: Part) -> Result<ObjectId> {
        sc.get(&self.of(kind, part))
    }

    fn anchors(&self, sc: &Scene) -> Result<[ObjectId; 6]> {
        six(|p| sc.get(card(&self.prop)["anchors"][p.name()]["object"].as_str().unwrap_or("")))
    }

    fn ends(&self, sc: &Scene) -> Result<[ObjectId; 6]> {
        six(|p| self.thread(sc, "end", p))
    }

    fn grab(&self, sc: &Scene) -> Option<ObjectId> {
        sc.find(&format!("{}_grab", self.prop.name))
    }

    fn bars(&self) -> impl Iterator<Item = (&str, &str)> {
        let bars = card(&self.prop)["bars"].as_object().into_iter().flatten();
        bars.filter_map(|(k, v)| Some((k.as_str(), v.as_str()?)))
    }

    fn clock(&mut self, ctx: &Ctx, first: i64) {
        self.frames = (first..=last(ctx, &self.m)).map(|f| f as f64).collect();
        self.ts = self.frames.iter().map(|f| ctx.time(*f)).collect();
    }

    /// Where something is hidden already on every frame (a project's keys hide a thread over a span its lens would see it cross
    /// her face); without keys `else_`.
    fn hidden(&self, sc: &mut Scene, ob: ObjectId, else_: bool) -> Result<Vec<bool>> {
        let v = sc.curve(ob, "hide_render", 0, &self.frames)?;
        Ok(v.map_or_else(|| vec![else_; self.frames.len()], |v| v.iter().map(|x| *x >= 0.5).collect()))
    }

    fn hide(&self, sc: &mut Scene, ob: ObjectId, hidden: impl Iterator<Item = bool>) -> Result<()> {
        let v: Vec<f64> = hidden.map(f64::from).collect();
        key_prop(sc, ob, "hide_render", 0, &self.frames, &v, How::CONSTANT)
    }

    /// Keys these curves (thread and points, [`Drawing::points`] a frame in the world) and the snips' empties, in the prop
    /// root's frame.
    fn key_lines(&self, sc: &mut Scene, lines: &[(ObjectId, &[DVec3])], snips: &[(ObjectId, &[DVec3])]) -> Result<()> {
        let into = inverse(sc.world(self.prop.root)?)?.to_f64();
        let row = |i: usize| (DVec3::new(into[i][0], into[i][1], into[i][2]), into[i][3]);
        let rows: [(DVec3, f64); 3] = std::array::from_fn(row);
        let points = self.drawing.points;
        let mut todo: Vec<(Data, Option<usize>, &[DVec3])> = Vec::new();
        for (o, line) in lines {
            let curve = sc.data(*o).ok_or_else(|| anyhow!("{} is no curve", sc.name(*o).repr()))?;
            todo.extend((0..points).map(|q| (curve, Some(q), *line)));
        }
        todo.extend(snips.iter().map(|(o, at)| (Data::from(*o), None, *at)));
        let one = |&(owner, q, at): &(Data, Option<usize>, &[DVec3])| {
            let path = q.map_or_else(|| "location".to_owned(), |q| format!("splines[0].points[{q}].co"));
            let (skip, step) = q.map_or((0, 1), |q| (q, points));
            let axis = |(r, t): &(DVec3, f64)| at.iter().skip(skip).step_by(step).map(|p| r.dot(*p) + t).collect::<Vec<f64>>();
            (owner, path, rows.each_ref().map(axis))
        };
        let keyed: Vec<(Data, String, [Vec<f64>; 3])> = todo.par_iter().map(one).collect();
        let writes: Vec<KeyWrite> = keyed
            .iter()
            .flat_map(|(owner, path, axes)| {
                axes.iter().enumerate().map(|(c, values)| KeyWrite {
                    owner: *owner,
                    path,
                    index: c as i32,
                    frames: &self.frames,
                    values,
                    options: How::LINEAR.options(None),
                })
            })
            .collect();
        sc.key_many(&writes).map(drop)
    }

    /// Keys the threads and their cut pieces: `drawn` says where one is to be seen beside its own.
    fn key_threads(&self, sc: &mut Scene, threads: &[Thread; 6], kept: bool, drawn: impl Fn(Part, usize) -> bool) -> Result<()> {
        let (mut lines, mut snips) = (Vec::new(), Vec::new());
        for (part, t) in PARTS.into_iter().zip(threads) {
            lines.push((self.thread(sc, "thread", part)?, &t.main[..]));
            lines.push((self.thread(sc, "cut", part)?, &t.low[..]));
            snips.push((self.thread(sc, "snip", part)?, &t.snip[..]));
        }
        self.key_lines(sc, &lines, &snips)?;
        for (part, t) in PARTS.into_iter().zip(threads) {
            for (kind, show) in [("thread", &t.show_main), ("cut", &t.show_low)] {
                let o = self.thread(sc, kind, part)?;
                let was = if kept { self.hidden(sc, o, false)? } else { vec![false; show.len()] };
                self.hide(sc, o, show.iter().zip(was).enumerate().map(|(i, (show, was))| was || !show || !drawn(part, i)))?;
            }
        }
        Ok(())
    }

    /// `width`: every thread's and cut piece's radius over time (eased keys).
    fn key_width(&self, sc: &mut Scene) -> Result<()> {
        if self.plan.width.is_empty() {
            return Ok(());
        }
        let r = eased_keys(&self.ts, &self.plan.width);
        for part in PARTS {
            for kind in ["thread", "cut"] {
                let o = self.thread(sc, kind, part)?;
                let curve = sc.data(o).ok_or_else(|| anyhow!("{} is no curve", sc.name(o).repr()))?;
                key_prop(sc, curve, "bevel_depth", 0, &self.frames, &r, How::LINEAR)?;
            }
        }
        Ok(())
    }

    /// Her threads, their cut pieces and the control hidden on every frame she is not drawn in: another take of hers may stand
    /// where she stood.
    fn unshown(&self, ctx: &mut Ctx) -> Result<()> {
        let Some(shown) = shown(ctx, &self.m, &self.frames) else { return Ok(()) };
        let sc = &mut ctx.sc;
        let mut obs = self.bars().map(|(_, o)| sc.get(o)).collect::<Result<Vec<ObjectId>>>()?;
        obs.extend(PARTS.into_iter().flat_map(|p| ["thread", "cut"].map(|k| self.of(k, p))).filter_map(|n| sc.find(&n)));
        for o in obs {
            let still = sc[o].hide_render;
            let was = self.hidden(sc, o, still)?;
            self.hide(sc, o, was.into_iter().zip(&shown).map(|(was, shown)| was || !shown))?;
        }
        Ok(())
    }

    /// Keys the hand bar up by its ends' rises and rolled by their difference, on top of what it is keyed to.
    fn raise_bar(&self, ctx: &mut Ctx, rise: &[[f64; 2]]) -> Result<()> {
        let ob = bar(ctx, &self.prop, "hand")?;
        let sc = &mut ctx.sc;
        let at = sc.object(ob).location;
        let loc = channels(sc, ob, "location", &self.frames, at)?;
        sc.set_rotation_mode(ob, "QUATERNION");
        let turn = sc.object(ob).rotation_quaternion;
        let rot = channels(sc, ob, "rotation_quaternion", &self.frames, turn)?;
        let x = anchor(&self.prop, Part::WristL)?[0].abs();
        let loc: Vec<DVec3> = loc.into_iter().map(DVec3::from).collect();
        let keys = Moves { loc: Vec::new(), rot: rot.into_iter().map(|q| q.map(|x| x as f32).into()).collect() };
        let (loc, rot) = th::raise_bar(&keys, &loc, rise, f64::from(x));
        let rot: Vec<[f64; 4]> = rot.iter().map(|q| q.to_f64()).collect();
        let loc: Vec<[f64; 3]> = loc.iter().map(DVec3::to_array).collect();
        key_vec(sc, ob, "rotation_quaternion", &self.frames, &rot, How::LINEAR)?;
        key_vec(sc, ob, "location", &self.frames, &loc, How::LINEAR)
    }

    fn report(&self, threads: Value, held: usize) -> Value {
        let ends = [self.frames[0] as i64, self.frames[self.frames.len() - 1] as i64];
        json!({"prop": self.prop.name, "frames": ends, "threads": threads, "bar_curves_stepped": held})
    }
}

/// A vector's keys on `frames`; `still` where a channel has none.
fn channels<const N: usize>(sc: &mut Scene, ob: ObjectId, path: &str, frames: &[f64], still: [f64; N]) -> Result<Vec<[f64; N]>> {
    let mut out = vec![still; frames.len()];
    for c in 0..N {
        if let Some(v) = sc.curve(ob, path, c as i32, frames)? {
            out.iter_mut().zip(v).for_each(|(o, v)| o[c] = v);
        }
    }
    Ok(out)
}

/// The threads of a member on a control, or in the world.
fn on_control(ctx: &mut Ctx, p: &mut Puppet, held: usize) -> Result<Value> {
    let from = ctx.frame(p.plan.from - p.plan.drop).floor() as i64 - 1;
    p.clock(ctx, from.max(ctx.start));
    let (anchors, ends, grab) = (p.anchors(&ctx.sc)?, p.ends(&ctx.sc)?, p.grab(&ctx.sc));
    let world = p.plan.world.on;
    let mut req = Request::new();
    anchors.iter().chain(&ends).for_each(|o| {
        req.world(*o);
    });
    let mut aims = None;
    let near = [p.m.bones.get("neck"), p.m.bones.get("head")];
    if world {
        let near: Vec<&str> = near.into_iter().flatten().collect();
        req.world(p.m.arm).bones(p.m.arm, &near, false, true, false);
        if let Some(g) = grab {
            req.world(g);
        }
        aims = Some(Aiming::read(ctx, &p.m, &p.plan, &mut req)?);
    }
    let got = ctx.sc.sample(&req, &p.frames, Then::Back)?;
    let (mut a, b) = (places(&got, &anchors)?, places(&got, &ends)?);
    let threads = if world {
        let axes = axes(&got, &p.m)?;
        let (neck, head) = (heads(&got, &p.m, p.m.bones.need("neck")?)?, heads(&got, &p.m, p.m.bones.need("head")?)?);
        let grab: Vec<DVec3> = match grab {
            Some(g) => got.matrix_world(g)?.iter().map(|m| wide(m.translation())).collect(),
            None => b.iter().map(|b| b[0]).collect(),
        };
        let land = match (&p.plan.world.land, aims.as_ref().and_then(|a| a.land.as_ref())) {
            (Some(l), Some(t)) => {
                let middle = t.points(&got)?.into_iter().map(|v| wide(v) - DVec3::Z * l.radius).collect::<Vec<_>>();
                Some((middle, l.radius))
            }
            _ => None,
        };
        let half = card(&p.prop)["leg_bar"]["half"].as_f64().ok_or_else(|| anyhow!("prop {}: no leg bar", p.prop.name.repr()))?;
        let cross = cross_plan(&p.ts, &p.plan, half);
        let turn = turn_of(&rest_frame(ctx, &p.m)?);
        let land = land.as_ref().map(|(m, r)| (&m[..], *r));
        let her = Her { axes: &axes, neck: &neck, head: &head, grab: &grab, land };
        th::drawn_world(&p.ts, &p.plan, &a, &b, &turn, &cross, &her, p.drawing)
    } else {
        let frame = frame_of(&ctx.sc.world(p.m.root)?).0;
        let floor = f64::from(frame.translation()[2]);
        let (threads, rise) = th::drawn(&p.ts, &p.plan, &mut a, &b, &turn_of(&frame), floor, p.drawing);
        if let Some(rise) = rise {
            p.raise_bar(ctx, &rise)?;
        }
        threads
    };
    p.key_threads(&mut ctx.sc, &threads, true, |part, _| p.plan.parts.contains(&part))?;
    p.key_width(&mut ctx.sc)?;
    p.unshown(ctx)?;
    let said: Map<String, Value> =
        PARTS.iter().zip(&threads).map(|(p, t)| Ok((p.name().to_owned(), serde_json::to_value(&t.report)?))).collect::<Result<_>>()?;
    Ok(p.report(said.into(), held))
}

fn turn_of(frame: &Matrix4) -> DMat3 {
    frame.to_3x3().into()
}

/// Her rest frame, no scale: the cast's `at` and `yaw` under her root's parent, what it is before her root is keyed.
fn rest_frame(ctx: &mut Ctx, m: &Member) -> Result<Matrix4> {
    let at = m.spec.get("at").map_or(Ok(Vector3::ZERO), vec3)?;
    let yaw = m.spec.get("yaw").and_then(Value::as_f64).unwrap_or(0.0).to_radians();
    let own = Matrix4::from_translation(at) * Euler::new([0.0, 0.0, yaw as f32], EulerOrder::Xyz).to_matrix().to_4x4();
    Ok(frame_of(&(parent_frame(ctx, m.root)? * own)).0)
}

/// The frame an object's own channels are in.
fn parent_frame(ctx: &mut Ctx, ob: ObjectId) -> Result<Matrix4> {
    let Some(parent) = ctx.sc.parent(ob) else { return Ok(Matrix4::IDENTITY) };
    let back = ctx.sc[ob].matrix_parent_inverse;
    let back = Matrix4::from(std::array::from_fn::<[f64; 4], 4, _>(|i| std::array::from_fn(|j| back[4 * i + j])));
    Ok(ctx.sc.world(parent)? * back)
}

/// Her collision bodies the threads keep off: not her hair's, ears', skirt's (they move) nor her hands' (the tails run through
/// her fist).
fn body_shapes(ctx: &mut Ctx, m: &Member) -> Result<Shapes> {
    let mut shapes = Shapes::default();
    let Some(record) = &m.rig else { return Ok(shapes) };
    let mut rig = Rig::deserialize(&**record).map_err(|e| anyhow!("{}: rig.json: {e}", m.name))?;
    let bones = &ctx.sc[ctx.sc.armature_of(m.arm)?].bones;
    let mut skip: BTreeSet<&str> = rig.chains.iter().flat_map(|c| &c.bones).map(String::as_str).collect();
    skip.extend(["wrist.L", "wrist.R"].iter().filter_map(|w| m.bones.get(w)));
    let hands: Vec<&str> = ["wrist.L", "wrist.R"].iter().filter_map(|w| m.bones.get(w)).collect();
    let above = |name: &str| bones.iter().find(|b| b.name == name).and_then(|b| b.parent.as_deref());
    let in_hand = |name: &str| std::iter::successors(Some(name), |n| above(n)).any(|n| hands.contains(&n));
    let keep: Vec<bool> = rig
        .bodies
        .iter()
        .map(|b| {
            let there = |n: &str| !skip.contains(n) && bones.iter().any(|b| b.name == n) && !in_hand(n);
            b.geom.is_some() && b.bone.as_deref().is_some_and(there)
        })
        .collect();
    let mut keep = keep.into_iter();
    rig.bodies.retain(|_| keep.next().unwrap_or(false));
    shapes.add_model(&rig.bodies, ctx.sc.name(m.arm), &BTreeSet::new());
    shapes.finish();
    Ok(shapes)
}

/// Moves each point that may be moved out of the shapes by its deepest penetration, each kind of shape in turn, all measured
/// where the points were.
fn push_out(shapes: &[Shape], points: &mut [DVec3], may: &[bool]) {
    for (p, _) in points.iter_mut().zip(may).filter(|(_, may)| **may) {
        let at = p.to_array();
        for kind in shapes.chunk_by(|a, b| a.kind == b.kind) {
            let mut most: Option<(f64, V3)> = None;
            for s in kind {
                let (deep, out) = s.depth(at, RADIUS);
                if most.is_none_or(|m| deep > m.0) {
                    most = Some((deep, out));
                }
            }
            if let Some((deep, out)) = most.filter(|m| m.0 > 0.0) {
                *p += DVec3::from(out) * deep;
            }
        }
    }
}

/// The tails' air: `tails.wind` (a vector, or a wind table as `[sim.<cast>]`'s), else the member's own `[sim.<cast>] wind` (keys,
/// gusts; its carrier left out), else still air.
fn air(ctx: &Ctx, p: &Puppet) -> Result<Air> {
    let own = p.plan.tails.as_ref();
    let seed = own.map_or(0, |t| t.seed);
    let table: Map<String, Value> = match own.and_then(|t| t.wind.as_ref()) {
        Some(Wind::Fixed(v)) => return Ok(Air::still((*v).into(), RIPPLE[0], seed)),
        Some(Wind::Table(t)) => from_toml(&toml::Value::Table(t.clone())).as_object().cloned().unwrap_or_default(),
        None => match ctx.section("sim", &p.m.name).and_then(|s| s.get("wind")) {
            Some(Value::Object(t)) => t.clone(),
            Some(v @ Value::Array(_)) => return Ok(Air::still(wide(vec3(v)?), RIPPLE[0], seed)),
            _ => return Ok(Air::still(DVec3::ZERO, RIPPLE[0], seed)),
        },
    };
    let first = p.ts[0];
    let mut table = table;
    table.remove("carrier");
    let bad = |e: &dyn std::fmt::Display| anyhow!("perform.{}.marionette.tails: wind: {e}", p.m.name);
    for key in ["direction", "speed"] {
        crate::sim::shift_keys(&mut table, key, first).ok_or_else(|| bad(&format!("{key}: keys are [[t, ...], ...] on clip seconds")))?;
    }
    let blown = Blown::new(&table, None, ctx.fps).map_err(|e| bad(&e))?;
    let mean = p.ts.iter().map(|t| blown.mean_at(t - first).into()).collect();
    Ok(Air::over(mean, p.ts.clone(), RIPPLE[0], seed))
}

/// The scissors where they lie: their prop, what the ropes need of them.
fn scissors(ctx: &mut Ctx, p: &Puppet) -> Result<Option<(Prop, Scissors)>> {
    let Some(s) = &p.plan.world.scissors else { return Ok(None) };
    let Some(prop) = ctx.props.get(&s.prop).cloned() else { return Ok(None) };
    let grips = prop.uses("grip");
    let grip = grips.iter().find(|u| u["name"] == "hold").or(grips.first());
    let hold = grip.and_then(|g| g.get("point")).map_or(Ok(Vector3::ZERO), vec3)?;
    let look = prop.uses("look").iter().rfind(|u| u["name"] == "cut");
    let object = look.and_then(|u| u["object"].as_str()).map_or_else(|| format!("{}_cut", prop.name), str::to_owned);
    let lies = ctx.sc.world(prop.root)?;
    let cut = match (ctx.sc.find::<mk_scene::Object>(&object), look.and_then(|u| u.get("point"))) {
        (Some(o), _) => inverse(lies)? * ctx.sc.world(o)?.translation(),
        (None, Some(at)) => vec3(at)?,
        _ => Vector3::new(0.0, 0.0, 0.035),
    };
    let to_parent = inverse(parent_frame(ctx, prop.root)?)?;
    Ok(Some((prop, Scissors { lies, to_parent, hold, cut })))
}

fn key_scissors(ctx: &mut Ctx, p: &Puppet, prop: &Prop, k: &ScissorsKeys) -> Result<Value> {
    let root = prop.root;
    let loc: Vec<[f64; 3]> = k.loc.iter().map(|v| v.to_f64()).collect();
    let mut rot: Vec<[f64; 4]> = k.rot.iter().map(|q| q.to_f64()).collect();
    continuous(&mut rot);
    ctx.sc.edit(root).rotation_mode = "QUATERNION".into();
    key_vec(&mut ctx.sc, root, "location", &p.frames, &loc, How::LINEAR)?;
    key_vec(&mut ctx.sc, root, "rotation_quaternion", &p.frames, &rot, How::LINEAR)?;
    let blades = ctx.sc[root].custom.0.contains_key("open");
    if blades {
        key_prop(&mut ctx.sc, root, "[\"open\"]", 0, &p.frames, &k.open, How::LINEAR)?;
    } else {
        ctx.warn(format_args!(
            "perform.{}.marionette.scissors: {} has no `open` root property: its blades are not keyed (a library:paper_scissors \
             has one)",
            p.m.name,
            prop.name.repr()
        ));
    }
    let held = np::py_round(k.held as f64 / ctx.fps, 2);
    Ok(json!({"prop": prop.name, "held_s": held, "blades": blades.then_some("open")}))
}

/// Ties the threads on where she has settled: perform kept her body to her motion.
fn tie_settled(ctx: &mut Ctx, p: &Puppet) -> Result<()> {
    let settled = ctx.settled();
    let sems: Vec<&str> = ENDS.iter().map(|e| e.0).chain(["arm.L", "arm.R"]).collect();
    let names = sems.iter().map(|s| p.m.bones.need(s)).collect::<Result<BTreeSet<_>>>()?;
    let mut req = Request::new();
    req.world(p.m.root).world(p.m.arm).bones(p.m.arm, &names.into_iter().collect::<Vec<_>>(), false, true, false);
    let got = ctx.sc.sample(&req, &[settled as f64], Then::Back)?;
    let frame = frame_of(&got.matrix_world(p.m.root)?[0]).0;
    let world = got.matrix_world(p.m.arm)?[0];
    let her = Settled { m: &p.m, got: &got, row: 0, into: inverse(frame)?, world };
    let at = sems.iter().map(|s| Ok((*s, her.at(s)?))).collect::<Result<Vec<_>>>()?;
    let ends = th::ends(|b| at.iter().find(|a| a.0 == b).expect("a bone of the ends").1, Some(p.plan.crown));
    tie(ctx, &p.m, &p.prop, &ends, &frame, settled as i32)
}

/// Whether (index root - wrist) x (little root - wrist) points into the palm, which looks down at rest.
fn palm_in(sc: &Scene, m: &Member, s: Side) -> Result<bool> {
    let at = |stem: &str| -> Result<Vector3> { Ok(Vector3::from(bone(sc, m.arm, m.bones.side(stem, s)?)?.head_local)) };
    let (wrist, index, little) = (at("wrist")?, at("index1")?, at("little1")?);
    Ok((index - wrist).cross(little - wrist)[2] < 0.0)
}

/// The threads of a marionette set free, or tails alone.
fn as_ropes(ctx: &mut Ctx, p: &mut Puppet, windows: &[&Window], held: usize) -> Result<Value> {
    p.clock(ctx, ctx.start);
    let n = p.frames.len();
    let steps: Vec<(&[i64], i64)> = windows.iter().map(|w| (&w.steps[..], w.to)).collect();
    let idx = ropes::held_from(ctx.start, n, &steps);
    let shown = shown(ctx, &p.m, &p.frames).unwrap_or_else(|| vec![true; n]);
    let ends = p.ends(&ctx.sc)?;
    if !p.plan.control && ctx.sc.parent(ends[0]) != Some(p.m.arm) {
        tie_settled(ctx, p)?;
    }
    let shapes = body_shapes(ctx, &p.m)?;

    // the walk: her hands and body, the anchors, the ends, the bones her collision bodies ride
    let hand = |s: Side| ["wrist", "index1", "middle1", "little1"].map(|k| (k, s));
    let missing: BTreeSet<String> = Side::BOTH.into_iter().flat_map(hand).map(|(k, s)| s.of(k)).filter(|k| !p.m.bones.has(k)).collect();
    if !missing.is_empty() {
        let missing: Vec<String> = missing.into_iter().collect();
        bail!("perform.{}.marionette: the model has no {} bone (her hands hold the threads and the scissors)", p.m.name, missing.join(", "));
    }
    let anchors = if p.plan.control { Some(p.anchors(&ctx.sc)?) } else { None };
    let grab = p.grab(&ctx.sc);
    let arm = p.m.arm;
    let mut req = Request::new();
    ends.iter().chain(anchors.iter().flatten()).chain(&grab).for_each(|o| {
        req.world(*o);
    });
    let mut seen: Vec<&str> = Vec::new();
    for s in Side::BOTH {
        for (k, s) in hand(s) {
            seen.push(p.m.bones.side(k, s)?);
        }
    }
    const BODY: [&str; 4] = ["head", "neck", "upper_body2", "center"];
    seen.extend(BODY.iter().filter_map(|b| p.m.bones.get(b)));
    req.world(arm).bones(arm, &seen, false, true, false);
    let ridden: Vec<&str> = shapes.sources.iter().map(|s| s.2.as_str()).collect();
    if !ridden.is_empty() {
        req.bones(arm, &ridden, true, false, false);
    }
    let got = ctx.sc.sample(&req, &p.frames, Then::Back)?;

    let posed = got.bones(arm)?;
    let world = got.matrix_world(arm)?;
    let columns = ridden.iter().map(|b| posed.index(b)).collect::<Result<Vec<_>>>()?;
    // each source as it was before she was stepped
    let sources: Vec<(Vec<DVec3>, Vec<DMat3>)> = columns
        .par_iter()
        .map(|&c| {
            let (turn, at): (Vec<DMat3>, Vec<DVec3>) = world
                .iter()
                .enumerate()
                .map(|(f, w)| {
                    let (r, at) = unscaled(&(*w * posed.frame(f)[c]));
                    (DMat3::from_cols_array(&r).transpose(), DVec3::from(at))
                })
                .unzip();
            (ropes::unstepped(&at, &idx), ropes::unstepped_turns(&turn, &idx))
        })
        .collect();
    let placed: Vec<Vec<Shape>> = (0..n)
        .into_par_iter()
        .map(|f| {
            let one = |s: &Shape| {
                let (at, turn) = &sources[s.src];
                let r: M3 = turn[f].transpose().to_cols_array();
                s.world(&r, at[f].to_array())
            };
            shapes.items.iter().map(one).collect()
        })
        .collect();
    let push = |f: usize, points: &mut [DVec3], may: &[bool]| push_out(&placed[f], points, may);
    let gravity = match ctx.section("sim", &p.m.name).and_then(|s| s.get("gravity")) {
        Some(v) if v.is_number() => v.as_f64().map(Over::Fixed),
        Some(v) => {
            let keys: Vec<[f64; 2]> = Vec::deserialize(v).map_err(|_| anyhow!("sim.{}: gravity is [[t, scale], ...]", p.m.name))?;
            Some(Over::Keys(keys))
        }
        None => None,
    };
    let weather = Weather::new(&p.ts, &p.plan, gravity.as_ref(), air(ctx, p)?, &push);
    let tied = places(&got, &ends)?;
    let has: Vec<Part> = match card(&p.prop)["threads"].as_array() {
        Some(t) => PARTS.into_iter().filter(|p| t.iter().any(|t| t == p.name())).collect(),
        None => PARTS.to_vec(),
    };
    let points = p.drawing.points;

    if !p.plan.control {
        // six tails; the control and the whole threads never drawn
        let mut never = p.bars().map(|(_, o)| ctx.sc.get(o)).collect::<Result<Vec<ObjectId>>>()?;
        for part in PARTS {
            never.push(p.thread(&ctx.sc, "thread", part)?);
        }
        for o in never {
            p.hide(&mut ctx.sc, o, std::iter::repeat_n(true, n))?;
        }
        let on: Vec<bool> = shown.iter().zip(&p.frames).map(|(s, f)| *s && *f >= ctx.frame0 as f64).collect();
        let settled = (ctx.settled() - ctx.start) as usize;
        let t = ropes::tails_alone(&p.ts, &p.plan, &idx, &tied, &on, settled, &weather, points);
        let mut lines = Vec::new();
        for (part, line) in PARTS.into_iter().zip(&t.threads) {
            lines.push((p.thread(&ctx.sc, "cut", part)?, &line[..]));
        }
        p.key_lines(&mut ctx.sc, &lines, &[])?;
        for ((o, _), part) in lines.iter().zip(PARTS) {
            p.hide(&mut ctx.sc, *o, on.iter().map(|on| !on || !has.contains(&part)))?;
        }
        p.key_width(&mut ctx.sc)?;
        let runs: Vec<[i64; 2]> = t.runs.iter().map(|r| r.map(|i| p.frames[i] as i64)).collect();
        let said = json!({"length_m": t.length, "runs": runs, "stretch_pct_max": t.stretch_pct_max, "points": ropes::PARTICLES});
        return Ok(json!({"prop": p.prop.name, "tails": said}));
    }

    let head = |sem: &str| heads(&got, &p.m, p.m.bones.need(sem)?);
    let hand_bones = |s: Side| -> Result<HandBones> {
        let at = |k: &str| heads(&got, &p.m, p.m.bones.side(k, s)?);
        Ok(HandBones { wrist: at("wrist")?, index: at("index1")?, middle: at("middle1")?, little: at("little1")?, palm_in: palm_in(&ctx.sc, &p.m, s)? })
    };
    let see = Seen {
        anchors: places(&got, &anchors.expect("on a control"))?,
        ends: tied,
        hands: [hand_bones(Side::L)?, hand_bones(Side::R)?],
        head: head("head")?,
        neck: head("neck")?,
        chest: head("upper_body2")?,
        hips: head("center")?,
        axes: axes(&got, &p.m)?,
        grab: match grab {
            Some(g) => got.matrix_world(g)?.iter().map(|m| wide(m.translation())).collect(),
            None => vec![DVec3::ZERO; n],
        },
    };
    let tool = scissors(ctx, p)?;
    let floor = f64::from(rest_frame(ctx, &p.m)?.translation()[2]);
    let freed = ropes::set_free(&p.ts, &p.plan, &idx, &see, tool.as_ref().map(|t| &t.1), floor, &weather, points);
    p.key_threads(&mut ctx.sc, &freed.threads, false, |part, i| shown[i] && has.contains(&part))?;
    let tool = match (&tool, &freed.scissors) {
        (Some((prop, _)), Some(k)) => key_scissors(ctx, p, prop, k)?,
        _ => Value::Null,
    };
    // the control only while she is shown, the leg bar never without knee threads
    let knees = has.iter().any(|p| matches!(p, Part::KneeL | Part::KneeR));
    let bars = p.bars().map(|(k, o)| Ok((k == "leg" && !knees, ctx.sc.get(o)?))).collect::<Result<Vec<(bool, ObjectId)>>>()?;
    for (gone, o) in bars {
        let was = p.hidden(&mut ctx.sc, o, false)?;
        p.hide(&mut ctx.sc, o, was.into_iter().zip(&shown).map(|(was, shown)| was || !shown || gone))?;
    }
    p.key_width(&mut ctx.sc)?;
    let tails = freed
        .tails
        .iter()
        .map(|t| {
            let mut v = serde_json::to_value(t)?;
            v["frames"] = json!(t.frames.map(|i| p.frames[i] as i64));
            if v.get("stretch_pct_max").is_some() {
                v["points"] = ropes::PARTICLES.into();
            }
            Ok(v)
        })
        .collect::<Result<Vec<Value>>>()?;
    let lengths: Map<String, Value> =
        PARTS.iter().zip(freed.lengths_m).map(|(p, l)| (p.name().to_owned(), np::py_round(l, 3).into())).collect();
    let mut names: Vec<&str> = has.iter().map(|p| p.name()).collect();
    names.sort_unstable();
    let mut said = p.report(json!(names), held);
    said["tails"] = tails.into();
    said["lengths_m"] = lengths.into();
    said["scissors"] = tool;
    Ok(said)
}

/// Holds the bars on her steps, window after window; how many curves were held, once a window.
fn step_bars(ctx: &mut Ctx, p: &Puppet, all: &[Window], mine: &[usize]) -> Result<usize> {
    let mut obs = p.bars().map(|(_, o)| ctx.sc.get(o)).collect::<Result<Vec<ObjectId>>>()?;
    if p.plan.world.on {
        // the surface and the grab step with her too
        obs.extend(["rest", "grab"].iter().filter_map(|k| ctx.sc.find::<mk_scene::Object>(&format!("{}_{k}", p.prop.name))));
    }
    if mine.is_empty() {
        return Ok(0);
    }
    let mut todo = Vec::new();
    for o in obs {
        if let Some(a) = ctx.sc.action_of(o) {
            todo.extend(ctx.sc[a].fcurves.iter().map(|&c| Hold { curve: ctx.sc.curve_id(c), windows: mine.to_vec() }));
        }
    }
    Ok(hold(&mut ctx.sc, &todo, all)?.iter().filter(|g| g.held()).count() * mine.len())
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let names: Vec<String> = ctx.cast.names().map(str::to_owned).collect();
    let mut steps: Option<Vec<Window>> = None;
    for name in names {
        let Some(spec) = ctx.section("perform", &name).filter(|s| s.contains_key("marionette")).cloned() else { continue };
        let spec: Table = spec;
        let m = ctx.cast.get(&name).expect("a name of the cast").clone();
        let Some((plan, prop)) = read(ctx, &m, &spec)? else { continue };
        let numbers = &card(&prop)["thread"];
        let (Some(points), Some(radius)) = (numbers["points"].as_f64(), numbers["radius"].as_f64()) else {
            bail!("prop {}: its card has no thread", prop.name.repr())
        };
        let drawing = Drawing { points: points as usize, radius };
        let mut p = Puppet { m, plan, prop, frames: Vec::new(), ts: Vec::new(), drawing };
        if steps.is_none() {
            steps = Some(windows(ctx)?);
        }
        let all = steps.as_deref().unwrap_or(&[]);
        let mine: Vec<usize> = (0..all.len()).filter(|&w| all[w].cast.contains(&name)).collect();
        let held = step_bars(ctx, &p, all, &mine)?;
        let said = if !p.plan.control || p.plan.world.free {
            let own: Vec<&Window> = mine.iter().map(|&w| &all[w]).collect();
            as_ropes(ctx, &mut p, &own, held)?
        } else {
            on_control(ctx, &mut p, held)?
        };
        ctx.log(format_args!("marionette {name} {said}"));
        out.insert(name, said);
    }
    Ok(out)
}
