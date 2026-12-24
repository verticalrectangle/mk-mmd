//! flight: props flown relative to a target by `[[flight]]` tables (docs/design.md: Flights; the maths is
//! [`mk_build::flight`]). Each flown prop hangs on its target: an empty `<prop>_pivot` rides the target (bone-parented to a
//! member's bone at the target's point, parented to her root or a prop, or standing at a world point), and the prop's root
//! copies its place (a Copy Location with offset, `mk_flight`) and is keyed the flight's moves as offsets from it, in the
//! target's frame. Whatever moves the target later (perform, a marionette, stepped) carries the prop with it, so a gaze at
//! the prop in perform and a camera aimed at it find it where it flies. The wire stage bakes it.

use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::{py_round, rint};
use mk_base::pyjson::{Repr, g};
use mk_base::xf::{Matrix4, Vector3};
use mk_build::flight::{self as fl, Eye, Flight};
use mk_ctx::keys::{How, key_prop};
use mk_ctx::rig::resolve_bone;
use mk_ctx::{Ctx, Flown, Report, Table, Target};
use mk_kit::paper_theatre::key_times;
use mk_scene::{Collection, CurveData, Data, Id, Interp, KeyOptions, KeyWrite, Object, ObjectId, Request, Sample, Stack, Then};
use serde_json::{Value, json};

/// The constraint a flown prop follows its pivot by until the wire stage bakes it.
pub const CONSTRAINT: &str = "mk_flight";

/// The project's `[[flight]]` tables, checked against the props.
pub fn flights(ctx: &mut Ctx) -> Result<Vec<Flight>> {
    let entries = match ctx.data.get("flight") {
        None => return Ok(Vec::new()),
        Some(Value::Array(a)) => a.clone(),
        Some(one @ Value::Object(_)) => vec![one.clone()],
        Some(_) => bail!("[[flight]]: expected an array of tables"),
    };
    let mut out: Vec<Flight> = Vec::with_capacity(entries.len());
    for (i, spec) in entries.iter().enumerate() {
        let f = fl::normalize(spec, i)?;
        let Some(prop) = ctx.props.get(&f.prop) else {
            let mut have: Vec<&str> = ctx.props.names().collect();
            have.sort_unstable();
            let have = if have.is_empty() { "none".to_owned() } else { have.join(", ") };
            bail!("{}: no prop {} (props: {have})", f.at, f.prop.repr());
        };
        if let Some(parent) = ctx.sc.parent(prop.root) {
            bail!(
                "{}: the prop's root has a parent ({}): a flight places it in the world, so drop its `parent` / `attach`",
                f.at,
                ctx.sc.name(parent)
            );
        }
        if out.iter().any(|o| o.prop == f.prop) {
            bail!("{}: prop {} is flown by two flights: one at a time", f.at, f.prop.repr());
        }
        out.push(f);
    }
    Ok(out)
}

/// The member a target stands on.
fn cast_of(target: &Value) -> Option<&str> {
    match target {
        Value::String(s) => Some(s.strip_prefix("cast:")?.split('.').next().unwrap_or("")),
        Value::Object(t) => t.get("cast")?.as_str(),
        _ => None,
    }
}

/// The target's frame: a member's root turn for a target on her, the world's axes otherwise.
pub fn frame_of(ctx: &mut Ctx, target: &Value) -> Result<DMat3> {
    match cast_of(target).and_then(|n| ctx.cast.get(n)).map(|m| m.root) {
        Some(root) => Ok(ctx.sc.world(root)?.to_3x3().normalized().into()),
        None => Ok(DMat3::IDENTITY),
    }
}

/// The empty `<prop>_pivot` riding the flight's target, its place set on the scene's first frame.
pub fn pivot(ctx: &mut Ctx, f: &Flight) -> Result<ObjectId> {
    let root = ctx.props.get(&f.prop).ok_or_else(|| anyhow!("{}: no prop {}", f.at, f.prop.repr()))?.root;
    let colls: Vec<Id<Collection>> = ctx.sc[root].collections.iter().filter_map(|c| ctx.sc.find(c)).collect();
    let pv = ctx.sc.make_empty(&format!("{}_pivot", f.prop), colls.first().copied(), None)?;
    ctx.sc.edit(pv).props.0.set("empty_display_size", f64::from(0.05f32));
    for c in colls.iter().skip(1) {
        ctx.sc.link(pv, Some(*c))?;
    }
    let start = ctx.start as f64;
    let wrong = |e: anyhow::Error| anyhow!("{}.target: {e}", f.at);
    let target = if f.target.is_null() {
        Target::Fixed(ctx.sc.world(root)?.translation())
    } else {
        Target::read(ctx, &f.target).map_err(wrong)?
    };
    let mut req = Request::new();
    target.ask(&mut req);
    let at = target.points(&ctx.sc.sample(&req, &[start], Then::Back)?).map_err(wrong)?[0];
    if let Some(name) = cast_of(&f.target) {
        let m = ctx.cast.get(name).ok_or_else(|| anyhow!("{}.target: no cast member {}", f.at, name.repr()))?;
        let bone = match &f.target {
            Value::String(s) => Some(s.split_once('.').map_or("", |b| b.1)).filter(|b| !b.is_empty()).or(Some("head")), // her eyes ride her head
            t => t["bone"].as_str().filter(|b| !b.is_empty()),
        };
        match bone {
            Some(b) => {
                let b = resolve_bone(&ctx.sc, m.arm, &m.bones, b)?;
                ctx.sc.set_parent_bone(pv, m.arm, &b)?;
            }
            None => ctx.sc.set_parent(pv, Some(m.root))?,
        }
    } else if let Some(prop) = f.target.get("prop").and_then(Value::as_str) {
        ctx.sc.set_parent(pv, ctx.props.get(prop).map(|p| p.root))?;
    } else if let Value::String(_) = f.target {
        let on = match target {
            Target::Origin(o) => o,
            Target::On { object, .. } | Target::Between { object, .. } => object,
            _ => bail!("{}.target: {} is no place a prop can ride", f.at, f.target.repr()),
        };
        ctx.sc.set_parent(pv, Some(on))?;
    }
    ctx.sc.place(pv, &Matrix4::from_translation(at), Some(ctx.start as i32))?;
    Ok(pv)
}

/// The root's place and turn keyed, a channel of each in turn.
pub fn key_root(ctx: &mut Ctx, root: ObjectId, frames: &[f64], at: &[DVec3], turn: impl IntoIterator<Item = DMat3>, how: How) -> Result<()> {
    ctx.sc.set_rotation_mode(root, "XYZ");
    let turn = fl::eulers(turn);
    for c in 0..3 {
        let place: Vec<f64> = at.iter().map(|p| p[c]).collect();
        let angle: Vec<f64> = turn.iter().map(|e| f64::from(e.angles[c])).collect();
        key_prop(&mut ctx.sc, root, "location", c as i32, frames, &place, how)?;
        key_prop(&mut ctx.sc, root, "rotation_euler", c as i32, frames, &angle, how)?;
    }
    Ok(())
}

/// A move as the reports tell it.
fn leg(l: &fl::Leg) -> Value {
    let round = |v: DVec3| v.to_array().map(|x| py_round(x, 4));
    let (t0, t1) = (py_round(l.mv.t0, 4), py_round(l.mv.t1, 4));
    json!({"do": l.mv.name(), "t0": t0, "t1": t1, "from": round(l.from), "to": round(l.to)})
}

/// The `flight` stage: every flown prop hung on its target and keyed its moves.
pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let frames = ctx.frames();
    let ts: Vec<f64> = frames.iter().map(|f| ctx.time(*f)).collect();
    let still = vec![DVec3::ZERO; ts.len()];
    for f in flights(ctx)? {
        let root = ctx.props.get(&f.prop).expect("checked").root;
        let home = ctx.sc.world(root)?; // where it was built: its wire's hand until keyed
        let pivot = pivot(ctx, &f)?;
        let frame = frame_of(ctx, &f.target)?;
        let path = fl::path(&f, &ts);
        let off: Vec<DVec3> = path.offset.iter().map(|o| frame * *o).collect();
        let name = ctx.sc.name(pivot).to_owned();
        if ctx.sc.constraint(Stack::from(root), CONSTRAINT)?.is_some() {
            ctx.sc.remove_constraint(Stack::from(root), CONSTRAINT)?;
        }
        ctx.sc.add_constraint(Stack::from(root), "COPY_LOCATION", |c| {
            c.name = CONSTRAINT.into();
            c.target = Some(name.clone());
            c.props.0.set("use_offset", true);
        })?;
        let turn = fl::attitude(&off, &still, &ts, &frame, &path.perch, f.show);
        key_root(ctx, root, &frames, &off, turn, How::LINEAR)?;
        let legs: Value = path.legs.iter().map(leg).collect();
        let target = if f.target.is_null() { json!("its own place") } else { f.target.clone() };
        ctx.flights.insert(f.prop.clone(), Flown { pivot, frame, home });
        ctx.log(format_args!("flight {} {} legs", f.prop, path.legs.len()));
        out.insert(f.prop.clone(), json!({"target": target, "pivot": name, "legs": legs}));
    }
    Ok(out)
}

/// The film pictures a flown prop's wings cycle through, one a pose.
const FILMS: f64 = 3.0;

/// The frames a flown prop is keyed on: every one, or its card's step grid (`dragonfly.step` poses a second from
/// `step_from`).
struct Grid {
    keys: Vec<f64>,
    /// The index of the frame each key shows.
    shown: Vec<usize>,
    interp: Interp,
    /// The pose each key shows, counted along the grid.
    pose: Vec<f64>,
}

impl Grid {
    fn new(ctx: &Ctx, card: &Table) -> Result<Grid> {
        let set = |k: &str| card.get("dragonfly").and_then(|d| d[k].as_f64()).unwrap_or(0.0);
        let (step, from) = (set("step"), set("step_from"));
        if step > ctx.fps {
            bail!("prop step = {} poses a second is more than the scene's {} frames", g(step), g(ctx.fps));
        }
        let t = key_times(ctx.start.into(), ctx.end.into(), ctx.frame0 as f64, ctx.fps, step, from)?;
        let at: Vec<f64> = t.times.iter().map(|t| rint(ctx.frame0 as f64 + t * ctx.fps)).collect();
        let last = (ctx.end - ctx.start) as f64;
        let origin = rint(ctx.frame0 as f64 + from * ctx.fps);
        let pose = |f: &f64| match step > 0.0 {
            true => ((f - origin + 0.5) / (ctx.fps / step)).floor(),
            false => f - ctx.frame0 as f64,
        };
        Ok(Grid {
            shown: at.iter().map(|f| (f - ctx.start as f64).clamp(0.0, last) as usize).collect(),
            pose: at.iter().map(pose).collect(),
            interp: if t.held { Interp::Constant } else { Interp::Linear },
            keys: t.frames,
        })
    }

    fn pick<T: Copy>(&self, v: &[T]) -> Vec<T> {
        self.shown.iter().map(|i| v[*i]).collect()
    }

    fn how(&self) -> How {
        How { interp: self.interp, ..How::LINEAR }
    }
}

fn point(v: &Value) -> DVec3 {
    DVec3::from_array([0, 1, 2].map(|i| v[i].as_f64().unwrap_or(0.0)))
}

/// Where a sampled object is on every frame.
fn places(got: &Sample, ob: ObjectId) -> Result<Vec<DVec3>> {
    Ok(got.matrix_world(ob)?.iter().map(|m| m.translation().into()).collect())
}

fn object(ctx: &Ctx, name: &Value) -> Result<ObjectId> {
    let name = name.as_str().unwrap_or("");
    ctx.sc.find::<Object>(name).ok_or_else(|| anyhow!("no object {}", name.repr()))
}

/// One film picture of every wing a pose; while it is perched, the picture it had as it settled.
fn key_films(ctx: &mut Ctx, variants: &Table, grid: &Grid, rest: &[f64]) -> Result<()> {
    let mut pose = grid.pose.clone();
    for i in 1..pose.len() {
        if rest[grid.shown[i]] > 0.5 {
            pose[i] = pose[i - 1];
        }
    }
    let count = variants.values().next().and_then(Value::as_array).map_or(0, Vec::len);
    for v in 0..count {
        let hidden: Vec<f64> = pose.iter().map(|p| if p.rem_euclid(FILMS) == v as f64 { 0.0 } else { 1.0 }).collect();
        for names in variants.values() {
            let o = object(ctx, &names[v])?;
            let away = hidden[0] != 0.0;
            for what in ["hide_render", "hide_viewport"] {
                let ob = ctx.sc.edit(o);
                *(if what == "hide_render" { &mut ob.hide_render } else { &mut ob.hide_viewport }) = away;
                key_prop(&mut ctx.sc, o, what, 0, &grid.keys, &hidden, How { interp: Interp::Constant, ..How::LINEAR })?;
            }
        }
    }
    Ok(())
}

/// The wire's curve: its points in the world, keyed.
fn key_wire(ctx: &mut Ctx, ob: ObjectId, grid: &Grid, wire: &fl::Wire) -> Result<()> {
    ctx.sc.set_parent(ob, None)?;
    ctx.sc.place(ob, &Matrix4::IDENTITY, None)?;
    let name = ctx.sc.name(ob).to_owned();
    let curve = ctx.sc[ob].data.as_ref().and_then(|d| ctx.sc.find::<CurveData>(d)).ok_or_else(|| anyhow!("{name}: not a curve"))?;
    let have = ctx.sc[curve].splines.first().map_or(0, |s| s.points.len());
    if have != wire.points {
        bail!("{name}: the wire has {have} points, the flight drew {}", wire.points);
    }
    let mut curves = Vec::with_capacity(3 * have);
    for q in 0..have {
        for c in 0..3 {
            let v: Vec<f64> = grid.shown.iter().map(|i| wire.at[i * have + q][c]).collect();
            curves.push((format!("splines[0].points[{q}].co"), c as i32, v));
        }
    }
    let owner = Data::from(curve);
    let options = KeyOptions::interp(grid.interp);
    let writes: Vec<KeyWrite> = curves
        .iter()
        .map(|(path, index, values)| KeyWrite { owner, path, index: *index, frames: &grid.keys, values, options: options.clone() })
        .collect();
    ctx.sc.key_many(&writes).map(drop)
}

/// The `wire` stage: every flown prop baked where its target ended up, and its wire drawn.
pub fn finish(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let frames = ctx.frames();
    let ts: Vec<f64> = frames.iter().map(|f| ctx.time(*f)).collect();
    for f in flights(ctx)? {
        let prop = ctx.props.get(&f.prop).expect("checked");
        let (root, card) = (prop.root, prop.card.clone());
        let flown = ctx.flights.get(&f.prop).cloned();
        let (pv, frame) = match &flown {
            Some(w) => (w.pivot, w.frame),
            None => (pivot(ctx, &f)?, frame_of(ctx, &f.target)?),
        };
        if ctx.sc.constraint(Stack::from(root), CONSTRAINT)?.is_some() {
            ctx.sc.remove_constraint(Stack::from(root), CONSTRAINT)?;
        }
        // one walk: the pivot, what it keeps off, the eye
        let mut req = Request::new();
        req.world(pv);
        let mut avoid = Vec::with_capacity(f.avoid.len());
        for (at, radius) in &f.avoid {
            let t = Target::read(ctx, at).map_err(|e| anyhow!("{}.avoid: {e}", f.at))?;
            t.ask(&mut req);
            avoid.push((t, *radius));
        }
        let eye = match &f.face {
            Some((Eye::Object(name), _)) => {
                let o = ctx.sc.find::<Object>(name).ok_or_else(|| {
                    anyhow!("{}.face.from: no object {} (a shot camera's object: `mk q BLEND --list objects`)", f.at, name.repr())
                })?;
                req.world(o);
                Some(o)
            }
            _ => None,
        };
        let got = ctx.sc.sample(&req, &frames, Then::Back)?;
        let target = places(&got, pv)?;
        let eye = match (&f.face, eye) {
            (_, Some(o)) => Some(places(&got, o)?),
            (Some((Eye::Point(p), _)), None) => Some(vec![*p; ts.len()]),
            _ => None,
        };
        let path = fl::path(&f, &ts);
        let mut at = fl::place(&f, &ts, &target, &frame, &path, eye.as_deref());
        let turn = fl::attitude(&at, &target, &ts, &frame, &path.perch, f.show);
        let anchors = card.get("use").and_then(|u| u["anchor"].as_array()).into_iter().flatten();
        let perch = anchors.filter(|a| a["name"] == "perch").find_map(|a| a.get("point")).map_or(DVec3::ZERO, point);
        for ((at, turn), on) in at.iter_mut().zip(&turn).zip(&path.perch) {
            *at -= *on * (*turn * perch); // perched: its feet on the target
        }
        let grid = Grid::new(ctx, &card)?;
        key_root(ctx, root, &grid.keys, &grid.pick(&at), grid.pick(&turn), grid.how())?;
        if ctx.sc[root].custom.0.contains_key("rest") {
            key_prop(&mut ctx.sc, root, "[\"rest\"]", 0, &grid.keys, &grid.pick(&path.rest), grid.how())?;
        }
        if let Some(films) = card.get("dragonfly").and_then(|d| d["objects"]["variants"].as_object()).filter(|v| !v.is_empty()) {
            key_films(ctx, films, &grid, &path.rest)?; // the wings' film stops shifting perched
        }
        let gap = |i: usize| (at[i] - target[i]).length() - f.clear;
        let free = (0..ts.len()).filter(|i| path.perch[*i] < 0.5);
        let clear = free.clone().map(gap).reduce(f64::min).map(|v| py_round(v, 4));
        let ends = [frames.first(), frames.last()].map(|f| f.map(|f| *f as i64));
        let legs: Value = path.legs.iter().map(leg).collect();
        let mut told = Report::new();
        told.insert("frames".into(), json!(ends));
        told.insert("legs".into(), legs);
        told.insert("clear_m".into(), json!(clear));
        told.insert("perched_frames".into(), (ts.len() - free.count()).into());
        let shown = |v: Option<f64>| v.map_or_else(|| "None".to_owned(), |v| Value::from(v).repr());
        let mut said = format!("clear {} m", shown(clear));
        if let Some(w) = card.get("wire").filter(|w| crate::read::truthy(w)) {
            let belly: Vec<DVec3> = at.iter().zip(&turn).map(|(p, m)| *p + *m * point(&w["belly"])).collect();
            let down: Vec<DVec3> = turn.iter().map(|m| -m.z_axis).collect();
            let home = match &flown {
                Some(w) => w.home,
                None => ctx.sc.world(root)?,
            };
            let hand = fl::hand_track(&f, &ts, (home * Vector3::from(point(&w["rest_hand"]))).into());
            let mut spheres = vec![(target.clone(), f.clear)];
            for (t, r) in &avoid {
                spheres.push((t.points(&got)?.into_iter().map(DVec3::from).collect(), *r));
            }
            let capsules: Vec<fl::Capsule> = match (&f.face, eye) {
                (Some((_, margin)), Some(eye)) => vec![(eye, target.clone(), 0.6 * margin)],
                _ => Vec::new(),
            };
            let points = w["points"].as_f64().map_or(fl::POINTS, |p| p as usize);
            let steel = fl::Steel { freq: f.freq, damp: f.damp, points, ..Default::default() };
            let wire = fl::wire(&hand, &belly, &down, &ts, &steel, &spheres, &capsules);
            let rest = fl::wire_rest(&hand, &belly, &down, &ts, points, steel.reach);
            let (line, end) = (object(ctx, &w["object"])?, object(ctx, &w["hand"])?);
            key_wire(ctx, line, &grid, &wire)?;
            ctx.sc.set_parent(end, None)?;
            for c in 0..3 {
                let v: Vec<f64> = grid.shown.iter().map(|i| hand[*i][c]).collect();
                key_prop(&mut ctx.sc, end, "location", c as i32, &grid.keys, &v, grid.how())?;
            }
            let (least, when) = fl::clearance(&wire, &spheres).expect("the target's own");
            let lag = wire.at.iter().zip(&rest.at).map(|(a, b)| (*a - *b).length()).fold(0.0, f64::max);
            let long = |row: &[DVec3]| py_round(row.windows(2).map(|p| (p[1] - p[0]).length()).sum(), 3);
            let (first, last) = (&wire.at[..points], &wire.at[wire.at.len() - points..]);
            let (least, lag) = (py_round(least, 4), py_round(lag, 4));
            said += &format!(", wire clear {} m, lag {} m", Value::from(least).repr(), Value::from(lag).repr());
            told.insert(
                "wire".into(),
                json!({"clear_m": least, "at_frame": frames[when] as i64, "lag_m": lag, "length_m": [long(first), long(last)]}),
            );
        }
        ctx.log(format_args!("flight {} {said}", f.prop));
        out.insert(f.prop.clone(), told.into());
    }
    Ok(out)
}
