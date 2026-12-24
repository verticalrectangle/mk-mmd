//! Hands that hold something (docs/design.md: Grips): the grip's frame from the prop's card and where the prop stands, the
//! finger rotations [`mkr_solve::grip`] finds on the member's own skin, and the goal that puts the wrist where they say.

use super::hand::Read;
use super::keyed::{Goal, rest_point, use_of};
use super::Arm;
use crate::read::{num, truthy};
use crate::moves::arm_rest;
use anyhow::{Context, Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec2, DVec3};
use mk_base::cache::Key;
use mk_base::npz::Data;
use mk_base::pyjson::{Repr, Style, dumps, float};
use mk_base::np::py_round;
use mk_base::xf::{Matrix4, Quaternion, Vector3};
use mk_build::fretting::{self as fr, Change, Chord, Neck, Note, Slur, State};
use mk_build::gripframe as gf;
use mk_build::moves as mv;
use mk_build::pentrack as pt;
use mk_build::pose_math::armreach::{self, ELBOW_DOWN, ELBOW_STEP, Reach};
use mk_build::pose_math::armtwist::{self, ArmPose, RestArm};
use mk_build::strum::{self, PickNote, Pluck, Pose, Technique};
use mk_build::{lanes, writing};
use mk_ctx::hand::RADIUS;
use mk_ctx::prop::vec3;
use mk_ctx::rig::{attach_to_bone, bone, palm_normal, rest, settled, world_head};
use mk_ctx::{Ctx, Job, Named, Prop, Side, Solved, Station, Table};
use mk_scene::ObjectId;
use mkr_solve::grip::hand::Skin;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;

/// Degrees between the rim's face and the palm: the grips a driver uses, from its outer side to the side that faces her.
const WHEEL_APPROACHES: [f64; 4] = [0.0, 30.0, 60.0, 90.0];
/// Degrees a wheel hand, and a fretting or picking one, bends against its forearm before the build says so.
const WRIST_BEND_WARN: f64 = 35.0;
const ARM_BEND_WARN: f64 = 55.0;
/// mm a pick hand's forearm may pass through the instrument, and the share of the arm's length its wrist may be away.
const FOREARM_CLIP_WARN: f64 = 10.0;
const REACH_WARN: f64 = 0.98;
/// Metres: what a forearm keeps clear of is read one point per cube this big.
const AVOID_CELL: f64 = 0.012;
/// Degrees the elbow of a held grip is turned round the shoulder-wrist line, at most, and the step.
const GRIP_TURN: i32 = 60;
const GRIP_TURN_STEP: usize = 5;

/// A hand's grip as solved.
#[derive(Clone)]
pub struct Grip {
    /// The IK's goal, world.
    pub goal: Matrix4,
    /// Every finger bone's own rotation.
    pub bones: Named<Quaternion>,
    pub digest: Table,
    pub pen: Option<Pen>,
    /// What the hand carries (a pick) and its frame in the wrist's.
    pub pick: Option<(ObjectId, Matrix4)>,
    /// What the next shape's solve starts from.
    reference: Option<Value>,
    /// A plucking hand's poses at its string.
    station: Option<Station>,
}

/// A pen in a hand: its prop, its frame in the wrist's, its rotation in the world while it writes, and where its nib goes.
#[derive(Clone)]
pub struct Pen {
    pub prop: Prop,
    target: DMat4,
    turn: DMat3,
    track: Arc<pt::Track>,
    shoulder: Option<DVec3>,
}

/// A hand's `grip`: the prop it names and the entry of its card.
#[derive(Default)]
pub struct Card {
    pub prop: Option<Prop>,
    pub entry: Option<Table>,
}

impl Card {
    /// Nothing for `rest` and unknown names, which the solve reports.
    pub fn of(ctx: &Ctx, h: &Table) -> Card {
        let Some(r) = h.get("grip").and_then(Value::as_str).filter(|r| *r != "rest") else { return Card::default() };
        let (name, point) = r.split_once(':').unwrap_or((r, ""));
        let Some(p) = ctx.props.get(name) else { return Card::default() };
        let entry = p.use_point("grip", Some(point).filter(|p| !p.is_empty())).ok().cloned();
        Card { prop: Some(p.clone()), entry }
    }

    pub fn is(&self, kind: &str) -> bool {
        self.entry.as_ref().is_some_and(|u| kind_of(u) == kind)
    }

    /// The prop and the entry of a grip that names both.
    pub fn both(&self) -> Option<(&Prop, &Table)> {
        self.prop.as_ref().zip(self.entry.as_ref())
    }
}

fn kind_of(entry: &Table) -> &str {
    entry.get("type").and_then(Value::as_str).unwrap_or("")
}

/// The card's neck entry.
pub fn neck_of(p: &Prop) -> Option<&Table> {
    p.uses("grip").iter().filter_map(Value::as_object).find(|g| kind_of(g) == "neck")
}

fn exact(m: Matrix4) -> DMat4 {
    m.into()
}

/// The frame with its axes unit.
fn unit3(m: DMat4) -> DMat3 {
    let m = DMat3::from_mat4(m);
    DMat3::from_cols(m.x_axis.normalize(), m.y_axis.normalize(), m.z_axis.normalize())
}

fn frame(r: DMat3, at: DVec3) -> DMat4 {
    DMat4::from_mat3_translation(r, at)
}

fn list(v: DVec3) -> Value {
    json!(v.to_array())
}

fn put_all(out: &mut Table, more: Value) {
    if let Value::Object(more) = more {
        out.extend(more);
    }
}

/// What a grip is solved for, and where.
struct Site {
    style: &'static str,
    prop: Value,
    params: Table,
    /// The grip's frame, world.
    g: DMat4,
    info: Table,
    p: Prop,
    /// The card's entry (a `use.rest` one for a hand that lies on something).
    u: Table,
    pick: Option<String>,
    across: bool,
    track: Option<(Arc<pt::Track>, Option<DVec3>)>,
    /// A wheel's approach and wrap are chosen for the arm.
    free: bool,
}

/// The arm in the frame of the prop it grips, as the settled pose has it.
struct ArmFrame {
    shoulder: DVec3,
    pole: DVec3,
    upper: f64,
    fore: f64,
    /// Which way the hand points (wrist to middle finger) in the wrist bone's own frame.
    hand: DVec3,
    up: DVec3,
    out: DVec3,
    to_prop: DMat4,
    to_world: DMat4,
}

/// The arm a neck or strum grip is solved with, and what places the elbow afterwards.
struct Carried {
    af: ArmFrame,
    /// The grip's frame in the prop's, its axes unit.
    local: DMat4,
    axes: DMat3,
    /// The elbow is chosen with the grip.
    free: bool,
}

/// A solve asked for.
struct Ask {
    style: &'static str,
    prop: Value,
    params: Table,
}

/// A solve's result as the stage reads it.
struct Answer(Solved);

impl Answer {
    fn target(&self) -> Result<DMat4> {
        let rows = self.0.array("target_in_wrist")?.rows::<4>()?;
        let rows: [[f64; 4]; 4] = rows.try_into().map_err(|_| anyhow!("target_in_wrist is (4, 4)"))?;
        Ok(DMat4::from_cols_array_2d(&rows).transpose())
    }

    fn report(&self) -> &Value {
        &self.0.report["report"]
    }

    /// A number of the report; None where it gives none.
    fn number(&self, key: &str) -> Option<f64> {
        self.report()[key].as_f64()
    }

    fn text(&self, name: &str) -> Result<&[String]> {
        match &self.0.array(name)?.data {
            Data::Text(t) => Ok(t),
            _ => bail!("{name} is not text"),
        }
    }

    /// (contact, gap mm).
    fn gaps(&self) -> impl Iterator<Item = (&String, Option<f64>)> {
        self.report()["contacts"].as_object().into_iter().flatten().filter(|c| c.1.is_object()).map(|(k, v)| (k, v["gap_mm"].as_f64()))
    }
}

/// The answers of some solves of one hand: kept ones read, the others solved side by side.
fn solve(ctx: &mut Ctx, skin: &Skin, asks: &[Ask], tag: &str) -> Result<Vec<Answer>> {
    let hand = Key::new("hand", mkr_solve::grip::CODE)
        .str(&skin.side.to_string())
        .json(&skin.names)?
        .pod(&skin.parents)
        .pod(&skin.heads)
        .pod(&skin.tails)
        .pod(&skin.rest_rot)
        .pod(&skin.v)
        .pod(&skin.w)
        .pod(&skin.arm_chain)
        .finish();
    let jobs: Vec<Job> = asks
        .iter()
        .map(|a| {
            let key = Key::new("grip", mkr_solve::grip::CODE).str(&hand).str(a.style).json(&a.prop)?.json(&a.params)?;
            Ok(Job { tag: tag.to_owned(), key: key.finish() })
        })
        .collect::<Result<_>>()?;
    let kept = ctx.solve_all("grip", &jobs, |todo, keep| {
        let done: Vec<Result<Solved>> = todo
            .par_iter()
            .map(|&i| {
                let a = &asks[i];
                let (arrays, report) = mkr_solve::grip::outcome(a.style, skin, &a.prop, &a.params)?;
                Ok(Solved { arrays, report })
            })
            .collect();
        for (&i, d) in todo.iter().zip(done) {
            keep.give(i, d.with_context(|| tag.to_owned())?)?;
        }
        Ok(())
    })?;
    Ok(kept.into_iter().map(|k| Answer(k.solved)).collect())
}

impl Arm<'_> {
    /// The rest head of one of this arm's bones, world.
    fn head(&self, ctx: &mut Ctx, stem: &str) -> Result<DVec3> {
        Ok(world_head(&mut ctx.sc, self.m.arm, self.m.bones.side(stem, self.side)?)?.into())
    }

    fn pole(&self, ctx: &Ctx) -> Result<ObjectId> {
        let ik = ctx.cast.get(&self.m.name).and_then(|m| m.ik[self.side]);
        Ok(ik.ok_or_else(|| anyhow!("{self}: the arm has no rig"))?.pole)
    }

    /// Puts the elbow's pole at a world point.
    fn place_pole(&self, ctx: &mut Ctx, at: DVec3) -> Result<()> {
        let pole = self.pole(ctx)?;
        ctx.sc.place(pole, &Matrix4::from_translation(at.into()), None)
    }

    fn frame_of(&self, ctx: &mut Ctx, p: &Prop) -> Result<ArmFrame> {
        let (arm, pole) = (self.m.arm, self.pole(ctx)?);
        let upper = self.m.bones.side("arm", self.side)?;
        let now = ctx.sc.world(p.root)?;
        let flat = || anyhow!("{self}: the prop {} is flat", p.name.repr());
        let got = settled(&mut ctx.sc, arm, &[upper], ctx.start + ctx.settle, &[p.root, pole])?;
        let to_prop = got.matrix_world(p.root)?[0].inverted().ok_or_else(flat)?;
        let shoulder = to_prop * (got.matrix_world(arm)?[0] * Vector3::from(got.bones(arm)?.head[0]));
        let turn = to_prop.to_3x3().normalized();
        let [a, e, w, f] = [self.head(ctx, "arm")?, self.head(ctx, "elbow")?, self.head(ctx, "wrist")?, self.head(ctx, "middle1")?];
        let b = (ctx.sc.world(arm)? * rest(&ctx.sc, arm, self.m.bones.side("wrist", self.side)?)?).to_3x3().normalized();
        Ok(ArmFrame {
            shoulder: shoulder.into(),
            pole: (to_prop * got.matrix_world(pole)?[0].translation()).into(),
            upper: (e - a).length(),
            fore: (w - e).length(),
            hand: DMat3::from(b).transpose() * (f - w).normalize(),
            up: (turn * Vector3::new(0.0, 0.0, 1.0)).into(),
            out: (turn * self.out.normalized()).into(),
            to_prop: exact(now.inverted().ok_or_else(flat)?),
            to_world: exact(now),
        })
    }
}

/// The pole of an elbow chosen with its grip, in the prop's frame: twice as far out from the shoulder-wrist line. None for a
/// straight arm, which has no bend to aim.
fn beyond(shoulder: DVec3, wrist: DVec3, elbow: DVec3) -> Option<DVec3> {
    let d = (wrist - shoulder).normalize();
    let foot = shoulder + (elbow - shoulder).dot(d) * d;
    ((elbow - foot).length() > 1e-3).then(|| elbow + 2.0 * (elbow - foot))
}

/// The surface entry of a `prop:surface` reference.
pub fn surface(ctx: &Ctx, at: &str, reference: &str) -> Result<(Prop, Table)> {
    use_of(ctx, at, reference, "surface")
}

fn size_of(u: &Table) -> Option<DVec2> {
    match u.get("size")?.as_array()?.as_slice() {
        [w, h, ..] => Some(DVec2::new(w.as_f64()?, h.as_f64()?)),
        _ => None,
    }
}

/// A hand with `steady = "prop:surface"` as the hand lying flat on the surface's far corner on its own side, holding it down
/// and riding the prop.
pub fn steady(ctx: &mut Ctx, arm: &Arm, h: &Table) -> Result<Table> {
    let at = format!("{arm}.steady");
    if let Some(k) = ["at", "rest", "grip", "keys", "ride"].iter().find(|k| h.get(**k).is_some_and(|v| !v.is_null())) {
        bail!("{at}: a steadying hand lies on its surface: not with `{k}`");
    }
    let st = &h["steady"];
    let mut own = Table::new();
    let st = st.as_object().unwrap_or_else(|| {
        own.insert("on".into(), st.clone());
        &own
    });
    let mut bad: Vec<&String> = st.keys().filter(|k| *k != "on" && *k != "at").collect();
    bad.sort_unstable();
    let Some(on) = st.get("on").and_then(Value::as_str).filter(|_| bad.is_empty()) else {
        let bad = bad.first().map_or(String::new(), |b| format!(" (unknown key {})", b.repr()));
        bail!("{at}: \"prop:surface\" or {{on = \"prop:surface\", at = [u, v]}}{bad}");
    };
    let (p, u) = surface(ctx, &at, on)?;
    if !u.contains_key("size") {
        bail!("{at}: the surface {} has no `size`", on.repr());
    }
    let place = match st.get("at").filter(|v| !v.is_null()).map(|v| v.as_array().map(Vec::as_slice)) {
        None => None,
        Some(Some([a, b])) => a.as_f64().zip(b.as_f64()).map(DVec2::from),
        Some(_) => bail!("{at}.at: expected [u, v]"),
    };
    let (point, dir, palm) = writing::steady_place(&u, !arm.side.right(), writing::STEADY_INSET, 0.012, place)?;
    let world = exact(ctx.sc.world(p.root)?);
    let mut out = h.clone();
    out.shift_remove("steady");
    put_all(
        &mut out,
        json!({"at": list(world.transform_point3(point)), "dir": list(world.transform_vector3(dir)),
               "palm": list(world.transform_vector3(palm)), "ride": ctx.sc[p.root].name}),
    );
    out.entry("fingers").or_insert_with(|| "flat".into());
    Ok(out)
}

/// The tip of a writing hand's `strokes` on every frame, on the surface where its prop stands now; the goal rides the prop,
/// so the marks go where the page goes when it is moved later.
fn strokes_track(ctx: &mut Ctx, arm: &Arm, strokes: &Value) -> Result<pt::Track> {
    let spec = writing::parse(strokes, &format!("{arm}.strokes"))?;
    let (p, u) = surface(ctx, &format!("{arm}.strokes.on"), &spec.on)?;
    let size = size_of(&u).unwrap_or(DVec2::INFINITY);
    if let Some((i, at)) = writing::off_surface(&spec, size, 1e-4) {
        let at = at.to_array().map(|v| py_round(v, 4));
        bail!(
            "{arm}.strokes: mark {i} draws at {}, off the surface {} ({} m across): a drawn mark stays on it (give a move in \
             the air a `lift`)",
            json!(at).repr(),
            spec.on.repr(),
            u.get("size").map_or("None".into(), Repr::repr)
        );
    }
    let frames = ctx.frames();
    let times: Vec<f64> = frames.iter().map(|&f| ctx.time(f)).collect();
    let root = exact(ctx.sc.world(p.root)?);
    let pos = writing::to_world(&writing::tip_uvh(&spec, &times), &writing::surface_axes(&u)?, &vec![root; frames.len()]);
    Ok(pt::Track { frames, pos })
}

/// Where the pen of a hand with `strokes` or a `track` goes: a bare name is the project's `tracks/<name>.json`, anything
/// ending in .json a file.
fn hand_track(ctx: &mut Ctx, arm: &Arm, h: &Table) -> Result<pt::Track> {
    if let Some(strokes) = h.get("strokes").filter(|v| !v.is_null()) {
        if h.get("track").is_some_and(|v| !v.is_null()) {
            bail!("{arm}: `strokes` or a `track`, not both");
        }
        return strokes_track(ctx, arm, strokes);
    }
    let name = h.get("track").and_then(Value::as_str).unwrap_or("");
    let file = if name.ends_with(".json") { name.to_owned() } else { format!("tracks/{name}.json") };
    let channel = h.get("channel").and_then(Value::as_str).unwrap_or("target");
    pt::Track::load(&ctx.path(file), channel).map_err(|e| anyhow!("{arm}: track {}: {e}", name.repr()))
}

/// The solver's writing posture of a pen hand: the user's keys win; the nib is the track's writing spot, the shoulder where
/// it is in the settled seated pose, the heading the character's, the pole the IK's own, and `table = "prop:use"` reads a
/// prop's rest plane.
fn pen_posture(ctx: &mut Ctx, arm: &Arm, h: &Table, pos: &[DVec3], pole: Vector3) -> Result<Table> {
    let upper = arm.m.bones.side("arm", arm.side)?;
    let got = settled(&mut ctx.sc, arm.m.arm, &[upper], ctx.start + ctx.settle, &[])?;
    let world = got.matrix_world(arm.m.arm)?[0];
    let shoulder = world * Vector3::from(got.bones(arm.m.arm)?.head[0]);
    let back = world.to_3x3() * Vector3::new(0.0, 1.0, 0.0);
    let mut user = h.get("posture").and_then(Value::as_object).cloned().unwrap_or_default();
    if let Some(table) = user.get("table").and_then(Value::as_str).map(str::to_owned) {
        let (p, u) = use_of(ctx, format_args!("{arm}: posture table"), &table, "rest")?;
        let Some(center) = u.get("center") else {
            bail!("{arm}: posture table {} is not a plane (a use.rest entry with a `center`)", table.repr());
        };
        let at = p.world(&mut ctx.sc, vec3(center)?)?;
        user.insert("table".into(), pt::table_spec(at.into(), u.get("radius").and_then(Value::as_f64), DVec3::Z));
    }
    if user.get("pole").is_none_or(Value::is_null) {
        user.insert("pole".into(), json!(pole.to_f64()));
    }
    let facing = DVec3::new(-f64::from(back[0]), -f64::from(back[1]), 0.0);
    pt::posture(Some(&user), pos, Some(facing), Some(shoulder.into()), 4)
}

/// The grip of a hand's table: its frame in the world, and what the solver is asked.
fn site(ctx: &mut Ctx, arm: &Arm, h: &Table, pole: Vector3, reference: Option<&Value>) -> Result<Site> {
    let r = h.get("grip").and_then(Value::as_str).unwrap_or("");
    let has = |k: &str| h.get(k).is_some_and(truthy);
    if r == "rest" {
        if has("track") || has("strokes") {
            bail!("{arm}: a track or strokes need a pen grip (grip = \"pen:barrel\"), not \"rest\"");
        }
        let Some(on) = h.get("rest").and_then(Value::as_str).filter(|r| !r.is_empty()) else {
            bail!("{arm}: grip = \"rest\" needs rest = \"prop:edge\" (a prop's use.rest point)");
        };
        let (p, u) = use_of(ctx, arm, on, "rest")?;
        let sc = &mut ctx.sc;
        let normal = p.world_dir(sc, u.get("normal").map_or(Ok(Vector3::new(0.0, 0.0, 1.0)), vec3)?)?;
        let at = rest_point(sc, &p, &u, h)? + normal * num(h, "lift", 0.0)?;
        let dir = h.get("dir").map_or(Ok(-arm.back + arm.out * 0.3f64), vec3)?;
        let mut params = Table::from_iter([("face".to_owned(), h.get("face").cloned().unwrap_or_else(|| "palm".into()))]);
        if let Some(n) = h.get("seeds").filter(|v| !v.is_null()) {
            params.insert("seeds".into(), n.clone());
        }
        let mut info = Table::new();
        info.insert("point".into(), json!(at.to_f64().map(|v| py_round(v, 3))));
        return Ok(Site {
            style: "rest",
            prop: json!({"surface": "plane"}),
            params,
            g: gf::surface_frame(at.into(), normal.into(), dir.into())?,
            info,
            p,
            u,
            pick: None,
            across: false,
            track: None,
            free: false,
        });
    }

    let (p, u) = use_of(ctx, format_args!("{arm}: grip"), r, "grip")?;
    let mut hh = h.clone();
    let mut track = None;
    if has("track") || has("strokes") {
        let t = hand_track(ctx, arm, h)?;
        let posture = pen_posture(ctx, arm, h, &t.pos, pole)?;
        let shoulder = posture.get("shoulder").map(vec3).transpose()?.map(DVec3::from);
        hh.insert("posture".into(), posture.into());
        track = Some((Arc::new(t), shoulder));
    }
    let free = kind_of(&u) == "ring" && hh.get("approach").is_none_or(|a| a == "auto");
    if free {
        hh.shift_remove("approach"); // chosen for the arm
    }
    let fingers = kind_of(&u) == "strum" && hh.get("technique").is_some_and(|t| t == "fingers");
    let gf::Style { name: mut style, prop, mut params } = gf::card_style(&u, &hh)?;
    let mut prop = Value::Object(prop);
    if track.is_some() && style != "pen" {
        bail!("{arm}: a track or strokes need a pen grip, {} is a {style} grip", r.repr());
    }
    let world = exact(ctx.sc.world(p.root)?);
    let sc = &mut ctx.sc;
    let field = |k: &str, or: Option<[f32; 3]>| match (u.get(k), or) {
        (Some(v), _) => vec3(v),
        (None, Some(d)) => Ok(d.into()),
        (None, None) => Err(anyhow!("the card's {} entry has no `{k}`", kind_of(&u))),
    };
    let int = |k: &str| hh.get(k).and_then(Value::as_f64).map(|v| v as i64).ok_or_else(|| anyhow!("no `{k}`"));
    let (mut pick, mut across) = (None, false);
    let mut info = Table::new();
    let toward = {
        let (l, r) = (arm.m.bones.need("arm.L")?, arm.m.bones.need("arm.R")?);
        (world_head(sc, arm.m.arm, l)? + world_head(sc, arm.m.arm, r)?) / 2.0f64
    };
    let g = match kind_of(&u) {
        "neck" => {
            let fret = int("fret")?;
            let (at, turn) = fr::neck_frame(&Neck::read(&u)?, fret)?;
            put_all(&mut info, json!({"fret": fret, "chord": hh.get("chord")}));
            if let Some(r) = reference {
                params.insert("ref".into(), r.clone());
            }
            world * frame(turn, at)
        }
        "strum" if fingers => {
            let Some(neck) = neck_of(&p) else {
                bail!("fingerstyle plays the strings of the card's neck entry, and {} has none", p.name.repr());
            };
            let string = int("string")?;
            let (problem, (at, turn)) = strum::pluck_prop(neck, &Neck::read(neck)?, &u, string)?;
            put_all(&mut info, json!({"technique": "fingers", "string": string, "anchor": problem["anchor"]["type"]}));
            (style, prop, params) = ("pluck", problem.into(), Table::new());
            if let Some(n) = hh.get("seeds").filter(|v| !v.is_null()) {
                params.insert("seeds".into(), n.clone());
            }
            world * frame(turn, at)
        }
        "strum" => {
            let held = u.get("pick").and_then(Value::as_object).ok_or_else(|| anyhow!("the card has no `pick`"))?;
            let tip = num(&hh, "tip", num(held, "tip", 0.008)?)?;
            let thumb = hh.get("thumb").and_then(Value::as_str).unwrap_or("neck").to_owned();
            if thumb != "neck" && thumb != "bridge" {
                bail!("thumb = {}: \"neck\" or \"bridge\"", thumb.repr());
            }
            let own = gf::strum_frame(
                p.world(sc, field("center", None)?)?.into(),
                p.world_dir(sc, field("normal", Some([0.0, -1.0, 0.0]))?)?.into(),
                p.world_dir(sc, field("along", Some([0.0, 0.0, 1.0]))?)?.into(),
                p.world_dir(sc, field("across", Some([1.0, 0.0, 0.0]))?)?.into(),
                tip,
                thumb == "neck",
                gf::STRUM_LEAN,
            )?;
            let hold = gf::hold_of(&u, &hh)?;
            across = hold == gf::Hold::Across;
            let g = gf::hand_frame(&own, hold);
            let name = if across { "across" } else { "along" };
            put_all(&mut info, json!({"thumb": thumb, "tip_mm": py_round(tip * 1000.0, 1), "hold": name}));
            pick = held.get("object").and_then(Value::as_str).map(str::to_owned);
            if let Some(palm) = u.get("palm").and_then(Value::as_object) {
                // the heel of the hand over the card's patch (the bridge)
                let inv = g.inverse();
                let of = |k: &str| palm.get(k).ok_or_else(|| anyhow!("the card's palm has no `{k}`"));
                let mut turn = |v: Vector3| -> Result<Value> {
                    let d: DVec3 = p.world_dir(sc, v)?.into();
                    Ok(list(inv.transform_vector3(d).normalize()))
                };
                let (normal, a, b) = (turn(vec3(of("normal")?)?)?, turn(field("across", None)?)?, turn(field("along", None)?)?);
                let center: DVec3 = p.world(sc, vec3(of("center")?)?)?.into();
                params.insert(
                    "palm".into(),
                    json!({"center": list(inv.transform_point3(center)), "normal": normal, "axes": [a, b],
                           "size": of("size")?, "lift": num(palm, "lift", 0.012)?}),
                );
                info.insert("palm".into(), true.into());
            }
            g
        }
        _ if style == "wheel" => {
            let clock = gf::clock_of(h, arm.side.right())?;
            let (g, _, flipped) = gf::ring_frame(
                p.world(sc, field("center", None)?)?.into(),
                p.world_dir(sc, field("axis", None)?)?.into(),
                num(&u, "radius", 0.0)?,
                p.world_dir(sc, Vector3::new(0.0, 0.0, 1.0))?.into(),
                clock,
                Some(toward.into()),
            )?;
            put_all(&mut info, json!({"clock": clock, "axis_flipped": flipped}));
            g
        }
        _ if style == "pinch" => gf::pinch_frame(
            p.world(sc, field("center", None)?)?.into(),
            p.world_dir(sc, field("axis", None)?)?.into(),
            p.world_dir(sc, field("normal", None)?)?.into(),
            num(&u, "span", 0.0)?,
            num(&params, "edge", 0.004)?,
            Some(toward.into()),
        )?,
        _ => {
            let m = sc.world(p.root)?; // the pen: the prop's own frame
            frame(m.to_3x3().normalized().into(), m.translation().into())
        }
    };
    Ok(Site { style, prop, params, g, info, p, u, pick, across, track, free })
}

/// The vertices of the prop's objects `names` in its frame, the first in each cube of [`AVOID_CELL`]: what a forearm keeps
/// clear of.
fn avoided(ctx: &mut Ctx, arm: &Arm, p: &Prop, names: &[Value]) -> Result<Vec<DVec3>> {
    let inv = ctx.sc.world(p.root)?.inverted().ok_or_else(|| anyhow!("{arm}: the prop {} is flat", p.name.repr()))?;
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for n in names {
        let ob = n.as_str().and_then(|n| ctx.sc.find::<mk_scene::Object>(n)).filter(|&o| ctx.sc[o].kind == "MESH");
        let ob = ob.ok_or_else(|| anyhow!("{arm}: the card's avoid object {} is not a mesh in the scene", n.repr()))?;
        let me = ctx.sc.mesh(ob, None)?;
        let to = exact(inv) * exact(me.matrix_world);
        for v in &me.vertices {
            let v = to.transform_point3(DVec3::from(v.map(f64::from)));
            if seen.insert((v / AVOID_CELL).floor().as_i64vec3()) {
                out.push(v);
            }
        }
    }
    Ok(out)
}

/// The arm a neck or strum grip is solved with: a fretting arm's elbow is the one its pole gives the IK; a pick hand's is
/// chosen with the grip (out from the shoulder, below it, its forearm clear of the card's `avoid` objects) unless the hand
/// gives a `pole`.
fn carrying(ctx: &mut Ctx, arm: &Arm, s: &mut Site, h: &Table) -> Result<Carried> {
    let af = arm.frame_of(ctx, &s.p)?;
    let local = af.to_prop * s.g;
    let axes = unit3(local);
    let (g0, back) = (local.w_axis.truncate(), axes.transpose());
    let strums = kind_of(&s.u) == "strum";
    let free = strums && h.get("pole").is_none_or(Value::is_null);
    let mut spec = json!({"shoulder": list(back * (af.shoulder - g0)), "a": af.upper, "b": af.fore});
    if free {
        (spec["up"], spec["out"]) = (list(back * af.up), list(back * af.out));
    } else {
        spec["pole"] = list(back * (af.pole - g0));
    }
    if let Some(names) = s.u.get("avoid").and_then(Value::as_array).filter(|a| strums && !a.is_empty()) {
        let points = avoided(ctx, arm, &s.p, names)?;
        let round = |v: DVec3| (back * (v - g0)).to_array().map(|c| mk_base::np::round(c, 5));
        spec["avoid"] = points.into_iter().map(|v| json!(round(v))).collect();
    }
    s.params.insert("arm".into(), spec);
    Ok(Carried { af, local, axes, free })
}

/// The grips of one hand's tables, their solves side by side. `pole` is where the elbow's pole stands (world), `reference`
/// the shape the hand comes from. Of several whose elbow is chosen, the last one's places the pole.
fn grips(ctx: &mut Ctx, read: &mut Read, arm: &Arm, hands: &[Table], pole: Vector3, reference: Option<&Value>) -> Result<Vec<Grip>> {
    let tag = format!("grip-{}-{}", arm.m.name, arm.side.letter());
    let told = |h: &Table, e: anyhow::Error| {
        let own = format!("{arm}: ");
        let text = e.to_string();
        if text.starts_with(&own) { e } else { anyhow!("{arm}: grip {}: {text}", h.get("grip").map_or("None".into(), Repr::repr)) }
    };
    let mut asked = Vec::with_capacity(hands.len());
    for h in hands {
        let mut s = site(ctx, arm, h, pole, reference).map_err(|e| told(h, e))?;
        let held = s.style != "rest" && matches!(kind_of(&s.u), "neck" | "strum");
        let carried = held.then(|| carrying(ctx, arm, &mut s, h)).transpose()?;
        asked.push((h, s, carried));
    }
    let mut out = Vec::with_capacity(hands.len());
    let radius = num(&hands[0], "skin_radius", RADIUS)?;
    let skin = read.skin(&mut ctx.sc, arm.m, arm.side, radius)?;
    let t0 = std::time::Instant::now();
    let asks: Vec<Ask> = asked
        .iter()
        .filter(|a| !a.1.free)
        .map(|(_, s, _)| Ask { style: s.style, prop: s.prop.clone(), params: s.params.clone() })
        .collect();
    let mut answers = solve(ctx, &skin, &asks, &tag)?.into_iter();
    let seconds = py_round(t0.elapsed().as_secs_f64(), 1);
    for (h, mut s, carried) in asked {
        let answer = if s.free {
            wheel(ctx, arm, h, &mut s, &skin, &tag)?
        } else {
            answers.next().expect("one an ask")
        };
        if let Some(c) = carried {
            settle_elbow(ctx, arm, &mut s, &c, &answer)?;
        }
        out.push(finish(ctx, arm, h, s, answer, seconds)?);
    }
    Ok(out)
}

/// One grip of a hand.
pub fn grip(ctx: &mut Ctx, read: &mut Read, arm: &Arm, h: &Table, pole: Vector3) -> Result<Grip> {
    Ok(grips(ctx, read, arm, std::slice::from_ref(h), pole, None)?.remove(0))
}

/// A wheel's grip chosen for the arm: the grips a driver uses are solved and each is scored by how straight the wrist is on
/// the forearm the arm makes, with the elbow in its pole's plane or, when the hand gives no `pole`, at the best elbow the arm
/// can have that is not inward of its shoulder and is below it. The straightest that meets the grip's gates wins. With a free
/// elbow the solver is given the arm too, so it looks for grips the forearm can meet straight.
fn wheel(ctx: &mut Ctx, arm: &Arm, h: &Table, s: &mut Site, skin: &Skin, tag: &str) -> Result<Answer> {
    let af = arm.frame_of(ctx, &s.p)?;
    let free = h.get("pole").is_none_or(Value::is_null);
    let wraps = match h.get("wrap").filter(|v| !v.is_null()) {
        Some(w) => vec![w.as_f64().ok_or_else(|| anyhow!("{arm}: wrap = {}: expected a number", w.repr()))? as i64],
        None => vec![-1, 1],
    };
    let local = af.to_prop * s.g;
    let (g0, back) = (local.w_axis.truncate(), unit3(local).transpose());
    let spec = json!({"shoulder": list(back * (af.shoulder - g0)), "a": af.upper, "b": af.fore,
                      "up": list(back * af.up), "out": list(back * af.out)});
    let ways: Vec<(f64, i64)> = WHEEL_APPROACHES.iter().flat_map(|&a| wraps.iter().map(move |&w| (a, w))).collect();
    let asks: Vec<Ask> = ways
        .iter()
        .map(|&(approach, wrap)| {
            let mut params = s.params.clone();
            put_all(&mut params, json!({"approach": approach, "wrap": wrap}));
            if free {
                params.insert("arm".into(), spec.clone());
            }
            Ask { style: s.style, prop: s.prop.clone(), params }
        })
        .collect();
    let answers = solve(ctx, skin, &asks, tag)?;

    struct Tried {
        way: (f64, i64),
        bend: Option<(f64, DVec3)>,
        ok: bool,
        wrist: DVec3,
        answer: Answer,
    }
    let mut tried = Vec::with_capacity(ways.len());
    for (way, answer) in ways.into_iter().zip(answers) {
        let at = local * answer.target()?.inverse();
        let (wrist, dir) = (at.w_axis.truncate(), at.transform_vector3(af.hand));
        let reach = Reach { shoulder: af.shoulder, wrist, upper: af.upper, fore: af.fore };
        let bend = if free {
            let all = reach.elbows(af.up, af.out, ELBOW_STEP, ELBOW_DOWN).into_iter().map(|e| (armreach::bend(e, wrist, dir), e));
            all.reduce(|a, b| if b.0 < a.0 { b } else { a })
        } else {
            let e = reach.pole_elbow(af.pole);
            Some((armreach::bend(e, wrist, dir), e))
        };
        let within = |k: &str| answer.number(k).unwrap_or(0.0) <= 1.0;
        let ok = answer.gaps().all(|g| g.1.is_some_and(|g| g <= 3.0)) && within("penetration_mm") && within("finger_clash_mm");
        tried.push(Tried { way, bend, ok, wrist, answer });
    }
    let rank = |t: &Tried| (t.bend.is_none(), !t.ok, t.bend.map_or(999.0, |b| b.0));
    tried.sort_by(|a, b| {
        let (a, b) = (rank(a), rank(b));
        (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2))
    });
    let told = |t: &Tried| t.bend.map(|b| py_round(b.0, 1));
    let all: Vec<Value> = tried.iter().map(|t| json!([t.way.0, t.way.1, told(t)])).collect();
    let best = tried.swap_remove(0);
    let reach = (best.wrist - af.shoulder).length() / (af.upper + af.fore);
    let bend = told(&best);
    put_all(
        &mut s.info,
        json!({"approach": best.way.0, "wrap": best.way.1, "wrist_bend_deg": bend,
               "elbow": if free && best.bend.is_some() { "chosen" } else { "pole" }, "reach": py_round(reach, 2), "tried": all}),
    );
    if reach > 1.0 {
        ctx.log(format_args!(
            "WARNING {arm}: the wheel is {reach:.2} arm lengths away: the arm stretches straight and the hand does not reach the \
             rim (move the seat closer, or lean in)"
        ));
    }
    if let Some(pole) = best.bend.filter(|_| free).and_then(|b| beyond(af.shoulder, best.wrist, b.1)) {
        arm.place_pole(ctx, af.to_world.transform_point3(pole))?;
        s.info.insert("pole".into(), json!(pole.to_array().map(|v| py_round(v, 3))));
    }
    if bend.is_none_or(|b| b > WRIST_BEND_WARN) {
        let what = match bend {
            Some(b) => format!(
                "the wrist bends {} deg against the forearm on the best grip of the wheel (over {})",
                float(b),
                float(WRIST_BEND_WARN)
            ),
            None => "no grip of the wheel leaves the elbow out and below the shoulder".into(),
        };
        ctx.log(format_args!(
            "WARNING {arm}: {what}: try another clock, move the seat, or give no `pole` so the elbow is chosen with the grip"
        ));
    }
    Ok(best.answer)
}

/// What the arm makes of a neck or strum grip: its numbers for the digest, its warnings, and the pole where the elbow chosen
/// with the grip points.
fn settle_elbow(ctx: &mut Ctx, arm: &Arm, s: &mut Site, c: &Carried, answer: &Answer) -> Result<()> {
    let r = answer.report();
    for k in ["wrist_bend_deg", "reach", "forearm_clear_mm", "knuckles_mm"] {
        if !r[k].is_null() {
            s.info.insert(k.into(), r[k].clone());
        }
    }
    if s.style == "neck" {
        // each pad on its string (across) where it is pressed (along)
        let pads = r["contacts"].as_object().into_iter().flatten().filter(|c| !c.1["dx_mm"].is_null());
        let pads: Table = pads.map(|(f, c)| (f.clone(), json!([c["across_mm"], c["dx_mm"]]))).collect();
        s.info.insert("pads_mm".into(), pads.into());
        if truthy(&r["from_ref"]) {
            s.info.insert("from_ref".into(), r["from_ref"].clone());
        }
    }
    let elbow = Some(&r["elbow"]).filter(|e| c.free && !e.is_null());
    s.info.insert("elbow".into(), if elbow.is_some() { "chosen" } else { "pole" }.into());
    if let Some(e) = elbow {
        let e: [f64; 3] = serde_json::from_value(e.clone())?;
        let elbow = c.axes * DVec3::from(e) + c.local.w_axis.truncate();
        let wrist = (c.local * answer.target()?.inverse()).w_axis.truncate();
        if let Some(pole) = beyond(c.af.shoulder, wrist, elbow) {
            arm.place_pole(ctx, c.af.to_world.transform_point3(pole))?;
            s.info.insert("pole".into(), json!(pole.to_array().map(|v| py_round(v, 3))));
        }
    }
    if let Some(bend) = answer.number("wrist_bend_deg").filter(|b| *b > ARM_BEND_WARN) {
        ctx.log(format_args!(
            "WARNING {arm}: the wrist bends {} deg against its forearm (over {}): the arm cannot bring the hand to the grip \
             straight (move the prop closer, or give the hand a `pole`)",
            float(bend),
            float(ARM_BEND_WARN)
        ));
    }
    if let Some(clear) = answer.number("forearm_clear_mm").filter(|c| *c < -FOREARM_CLIP_WARN) {
        ctx.log(format_args!(
            "WARNING {arm}: the forearm passes {:.0} mm into {} on its way to the strings: the arm is too short to come over the \
             body's edge there (wear it lower, or further to the side the arm comes from: [[prop]] wear.at)",
            -clear,
            s.p.name.repr()
        ));
    }
    if let Some(reach) = answer.number("reach").filter(|r| *r > REACH_WARN) {
        ctx.log(format_args!(
            "WARNING {arm}: the wrist is {reach:.2} arm lengths from the shoulder: the arm stretches straight (bring the prop \
             closer: [[prop]] wear.at, neck_deg)"
        ));
    }
    Ok(())
}

/// The bones' rotations of a row of an answer.
fn turns(names: &[String], quats: &[[f64; 4]]) -> Named<Quaternion> {
    let mut out = Named::default();
    for (b, q) in names.iter().zip(quats) {
        out.insert(b.as_str(), Quaternion::from(*q));
    }
    out
}

/// A solved grip as the stage keys it.
fn finish(ctx: &mut Ctx, arm: &Arm, h: &Table, s: Site, answer: Answer, seconds: f64) -> Result<Grip> {
    let r = answer.report();
    let contacts: Table = answer.gaps().map(|(k, g)| (k.clone(), json!(g))).collect();
    let mut warn: Vec<String> =
        answer.gaps().filter_map(|(k, g)| g.filter(|g| *g > 3.0).map(|g| format!("contact {k} {} mm", float(g)))).collect();
    for k in ["penetration_mm", "finger_clash_mm"] {
        if let Some(v) = answer.number(k).filter(|v| *v > 1.0) {
            warn.push(format!("{k} {} mm", float(v)));
        }
    }
    let mut digest = Table::new();
    put_all(
        &mut digest,
        json!({"style": s.style, "contacts_mm": contacts, "penetration_mm": r["penetration_mm"],
               "finger_clash_mm": r["finger_clash_mm"], "seconds": seconds}),
    );
    digest.extend(s.info);
    if !warn.is_empty() {
        ctx.log(format_args!("WARNING {arm} grip misses its gates: {}", warn.join("; ")));
        digest.insert("warnings".into(), json!(warn));
    }
    let target = answer.target()?;
    let length = bone(&ctx.sc, arm.m.arm, arm.m.bones.side("wrist", arm.side)?)?.length;
    let goal = Matrix4::from(gf::wrist_goal(&s.g, &target, length)?.1);
    let bones = turns(answer.text("bones")?, &answer.0.array("quats")?.rows::<4>()?);

    let mut pick = None;
    if let Some(name) = s.pick {
        let ob = ctx.sc.find(&name).ok_or_else(|| {
            anyhow!("{arm}: grip {}: the card's pick object {} is not in the scene", h["grip"].repr(), name.repr())
        })?;
        // the hand's frame in the wrist; the pick's own in it
        let hold = if s.across { gf::Hold::Across } else { gf::Hold::Along };
        pick = Some((ob, Matrix4::from(target * gf::hand_frame(&DMat4::IDENTITY, hold).inverse())));
    }
    let mut station = None;
    if answer.0.arrays.contains_key("pose_names") {
        let (names, all) = (answer.text("pose_names")?, answer.text("pose_bones")?);
        let quats = answer.0.array("pose_quats")?;
        let k = quats.shape.get(1).copied().unwrap_or(1).max(1);
        let quats: Vec<[f64; 4]> = quats.f64()?.as_chunks::<4>().0.to_vec();
        let fingers = [("index", Pluck::Index), ("middle", Pluck::Middle)];
        let poses = [Pose::Hover, Pose::Cross, Pose::Rest];
        let read = |n: &str| -> Option<(Pluck, Pose)> {
            let (f, p) = n.split_once('.')?;
            Some((fingers.iter().find(|x| x.0 == f)?.1, *poses.iter().find(|x| x.name() == p)?))
        };
        let mut of = Vec::with_capacity(names.len());
        for ((n, b), q) in names.iter().zip(all.chunks(k)).zip(quats.chunks(k)) {
            let (f, p) = read(n).ok_or_else(|| anyhow!("{arm}: the grip gives an unknown pose {}", n.repr()))?;
            of.push((f, p, turns(b, q)));
        }
        let (mut travel, mut curves) = (Vec::new(), Vec::new());
        for (name, f) in fingers {
            let (way, bent) = (&r["travel"][name], &r["curves"][name]);
            if way.is_object() {
                let at = |p: &Pose| way[p.name()].as_f64().ok_or_else(|| anyhow!("{arm}: the grip gives no travel of {name}"));
                travel.push((f, [at(&poses[0])?, at(&poses[1])?, at(&poses[2])?]));
            }
            for p in poses {
                if let Some(c) = bent[p.name()].as_array() {
                    curves.push((f, p, c.iter().filter_map(Value::as_f64).collect()));
                }
            }
        }
        station = Some(Station { goal, local: Matrix4::IDENTITY, bones: bones.clone(), poses: of, travel, curves });
    }
    let mut pen = None;
    if let Some((track, shoulder)) = s.track {
        let q: [f64; 4] = serde_json::from_value(answer.0.report["frame_world_quat"].clone())
            .map_err(|_| anyhow!("{arm}: the pen solve returned no writing orientation (frame_world_quat)"))?;
        let (lo, hi) = track.pos.iter().fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(a, b), p| (a.min(*p), b.max(*p)));
        let ends = [track.frames[0] as i64, track.frames[track.frames.len() - 1] as i64];
        digest.insert("writing".into(), r["writing"].clone());
        digest.insert("track".into(), json!({"frames": ends, "nib_mm": (hi - lo).to_array().map(|v| py_round(v * 1000.0, 1))}));
        pen = Some(Pen { prop: s.p.clone(), target, turn: pt::quat_matrix(q), track, shoulder });
    }
    let reference = (s.style == "neck").then(|| {
        let of = s.prop["targets"].as_array().into_iter().flatten();
        let of: Table = of.filter_map(|t| Some((t["finger"].as_str()?.to_owned(), json!([t["string"], t["fret"]])))).collect();
        let rows = target.transpose().to_cols_array_2d();
        json!({"angles": r["angles_deg"], "target_in_wrist": rows, "targets": of, "position": h.get("fret")})
    });
    Ok(Grip { goal, bones, digest, pen, pick, reference, station })
}

// ------------------------------------------------------------------------------------------------ fretting
/// The [audio] hits file's lanes when a fretting hand's `notes` name a `lane`.
fn lane_hits(ctx: &Ctx, h: &Table, at: &dyn std::fmt::Display) -> Result<Option<Table>> {
    let Some(lane) = h.get("notes").and_then(|n| n.get("lane")).filter(|l| !l.is_null()) else { return Ok(None) };
    let file = ctx.data.get("audio").and_then(|a| a.get("hits")?.as_str()).filter(|f| !f.is_empty()).ok_or_else(|| {
        anyhow!(
            "{at}: notes lane {} reads the [audio] hits file (write it with `mk timeline hits --notes NAME=STEM:LO-HI` and name \
             it in [audio] hits)",
            lane.repr()
        )
    })?;
    lanes::load(&ctx.path(file)).map(Some).map_err(|e| anyhow!("{at}: {e}"))
}

/// The notes the strum hand plays with `rhythm = "notes"`: the bass line of the other hand (`[pose.<cast>.hands.<other>]
/// notes`, gripping the prop's `neck`), each on the string the fretting hand plays it on, placed on the strum axis of the
/// strum entry `entry`. `side` is the picking hand's; `at` names the table in an error.
pub fn picked_notes(ctx: &mut Ctx, name: &str, side: Side, prop: &str, neck: &Table, entry: &Table, at: &str) -> Result<Vec<PickNote>> {
    let other = if side.right() { "L" } else { "R" };
    let h = ctx.section("pose", name).and_then(|p| p.get("hands")?.get(other)?.as_object());
    let Some(h) = h.filter(|h| h.get("notes").is_some_and(|n| !n.is_null())) else {
        bail!(
            "{at}: rhythm = \"notes\" plays the bass line of the fretting hand: give [pose.{name}.hands.{other}] notes = {{lane = \
             \"...\" | times = [[t, midi], ...]}}"
        );
    };
    let r = h.get("grip").and_then(Value::as_str).unwrap_or("");
    let (of, point) = r.split_once(':').unwrap_or((r, ""));
    if of != prop {
        bail!(
            "{at}: rhythm = \"notes\": the fretting hand must grip the neck of {} (its grip is {})",
            prop.repr(),
            r.repr()
        );
    }
    let p = ctx.props.get(prop).ok_or_else(|| anyhow!("{at}: no prop {}", prop.repr()))?;
    let played = p.use_point("grip", Some(point).filter(|p| !p.is_empty()))?;
    let hits = lane_hits(ctx, h, &at)?;
    let line = fr::line(&h["notes"], &Neck::read(played)?, hits.as_ref(), num(h, "move", fr::MOVE)?);
    strum::pick_notes(&line.map_err(|e| anyhow!("{at}: {e}"))?.0, &Neck::read(neck)?, entry)
}

/// What a fretting hand does over the clip.
pub struct Fretting {
    /// The shape it starts in.
    pub grip: Grip,
    pub changes: Vec<Change<(Matrix4, Named<Quaternion>)>>,
    pub states: Vec<State>,
    /// The notes of its line.
    pub placed: Option<Vec<Note>>,
}

/// The shapes solved so far.
struct Shapes<'a, 'b> {
    ctx: &'a mut Ctx,
    read: &'a mut Read,
    arm: &'a Arm<'b>,
    h: &'a Table,
    pole: Vector3,
    solved: Vec<(String, Grip)>,
    /// The first shape solved at each position.
    anchor: Vec<(i64, usize)>,
}

impl Shapes<'_, '_> {
    fn at(&self, fret: i64) -> Option<usize> {
        self.anchor.iter().find(|a| a.0 == fret).map(|a| a.1)
    }

    /// The grip of `chord` at `fret`, solved from the shape `after`.
    fn get(&mut self, fret: i64, chord: &Chord, after: Option<usize>) -> Result<usize> {
        let chord = chord.json();
        let key = dumps(&json!([fret, chord]), Style::PLAIN)?;
        if let Some(i) = self.solved.iter().position(|s| s.0 == key) {
            return Ok(i);
        }
        let mut h = self.h.clone();
        h.insert("fret".into(), fret.into());
        h.insert("chord".into(), chord);
        let from = after.and_then(|i| self.solved[i].1.reference.clone());
        let g = grips(self.ctx, self.read, self.arm, &[h], self.pole, from.as_ref())?.remove(0);
        self.solved.push((key, g));
        let i = self.solved.len() - 1;
        if self.at(fret).is_none() {
            self.anchor.push((fret, i));
        }
        Ok(i)
    }
}

/// The grips of a fretting hand over time: its `fret` (the position, under the index finger) and `chord` at the start, then
/// `keys = [{t, fret, chord, move}]`, or the shapes of its `notes`. Every distinct shape is solved once, in time order, each
/// from the shape it follows: the first solved at its position, so that every shape there keeps that hand and moves only its
/// own fingers, or, at a new position, the shape before it (the hand slides there). A change passes through both shapes eased
/// off the strings: the fingers lift over the first [`fr::LIFT`] of the move, the hand moves, and they land over the last.
pub fn neck_grips(ctx: &mut Ctx, read: &mut Read, arm: &Arm, h: &Table, entry: &Table, pole: Vector3) -> Result<Fretting> {
    let hits = lane_hits(ctx, h, arm)?;
    let states = Neck::read(entry).and_then(|n| fr::hand_states(h, &n, hits.as_ref()));
    let (states, placed) = states.map_err(|e| anyhow!("{arm}: {e}"))?;
    let keep = placed.is_some() && h["notes"].get("keep").is_some_and(truthy);
    let mut all = Shapes { ctx, read, arm, h, pole, solved: Vec::new(), anchor: Vec::new() };
    if keep {
        // each position's reference is its first shape that presses: the fingers are kept as a player keeps them, and the
        // lifted ones are no hand to hold the rest to
        for s in &states {
            if all.at(s.fret).is_none() && s.chord.pressing().next().is_some() {
                all.get(s.fret, &s.chord, None)?;
            }
        }
    }
    let mut seq = Vec::with_capacity(states.len());
    let mut prev: Option<(&State, usize)> = None;
    for s in &states {
        let g = all.get(s.fret, &s.chord, all.at(s.fret).or(prev.map(|p| p.1)))?;
        let mut via = Vec::new();
        if let Some((p, pg)) = prev.filter(|p| !keep && (p.0.fret, &p.0.chord) != (s.fret, &s.chord)) {
            via.push((fr::LIFT, all.get(p.fret, &fr::lifted(&p.chord), Some(pg))?));
            via.push((1.0 - fr::LIFT, all.get(s.fret, &fr::lifted(&s.chord), Some(g))?));
        }
        seq.push((s, g, via));
        prev = Some((s, g));
    }
    let Shapes { ctx, solved, .. } = all;
    let value = |i: usize| (solved[i].1.goal, solved[i].1.bones.clone());
    let changes = seq[1..]
        .iter()
        .map(|(s, g, via)| Change {
            land: ctx.frame(s.t.unwrap_or(0.0)),
            frames: (s.travel * ctx.fps).max(1.0),
            value: value(*g),
            via: via.iter().map(|&(share, i)| (share, value(i))).collect(),
        })
        .collect();
    let mut grip = solved[seq[0].1].1.clone();
    grip.digest.insert("states".into(), solved.iter().map(|s| Value::Object(s.1.digest.clone())).collect());
    if let Some(notes) = placed.as_ref().filter(|n| !n.is_empty()) {
        let set = |of: &dyn Fn(&Note) -> i64| {
            let mut v: Vec<i64> = notes.iter().map(of).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        let frets = set(&|n| n.fret);
        let mut line = json!({
            "notes": notes.len(), "shapes": states.len(), "strings": set(&|n| n.string), "positions": set(&|n| n.position),
            "open": notes.iter().filter(|n| n.fret == 0).count(), "frets": [frets[0], frets[frets.len() - 1]],
            "span_s": [py_round(notes[0].t, 3), py_round(notes[notes.len() - 1].t, 3)],
        });
        if keep {
            let count = |s: Slur| notes.iter().filter(|n| n.slur == Some(s)).count();
            line["keep"] = true.into();
            line["slurs"] = json!({"pull": count(Slur::Pull), "hammer": count(Slur::Hammer)});
        }
        grip.digest.insert("notes".into(), line);
    }
    Ok(Fretting { grip, changes, states, placed })
}

// ------------------------------------------------------------------------------------------------ strumming
/// The `[perform.<name>] strum` tables of a hand and how they are played, decided by the first with the card's strum entry:
/// a hand plays one way. None when there are none.
pub fn strum_specs(ctx: &Ctx, name: &str, side: Side, entry: &Table, at: &str) -> Result<Option<(Vec<Table>, Technique)>> {
    let specs = ctx.section("perform", name).and_then(|p| p.get("strum"));
    let all = match specs {
        Some(Value::Object(t)) => vec![t],
        Some(Value::Array(l)) => l.iter().filter_map(Value::as_object).collect(),
        _ => Vec::new(),
    };
    let mine = all.into_iter().filter(|s| s.get("hand").and_then(Value::as_str).unwrap_or("R") == side.letter());
    let mine: Vec<Table> = mine.cloned().collect();
    let Some(first) = mine.first() else { return Ok(None) };
    let how = strum::technique(first, Some(entry)).map_err(|e| anyhow!("{at}: perform.{name}.strum: {e}"))?;
    Ok(Some((mine, how)))
}

/// The goals of a pick hand at the two ends of its widest stroke: its grip's moved along the strum zone's `across` by half
/// the sweep of an accented stroke. None when perform strums with no hand of this side, or plays with the fingers.
fn stroke_ends(ctx: &mut Ctx, arm: &Arm, p: &Prop, u: &Table, goal: &Matrix4) -> Result<Vec<Matrix4>> {
    let specs = strum_specs(ctx, &arm.m.name, arm.side, u, &arm.to_string())?;
    let (Some((specs, Technique::Pick)), Some(across)) = (specs, u.get("across")) else { return Ok(Vec::new()) };
    let k = strum::params(&specs[0], Technique::Pick)?;
    let half = 0.5 * k.span * k.accent_gain.max(1.0);
    let across = p.world_dir(&mut ctx.sc, vec3(across)?)?;
    let across = across / across.length();
    Ok([-1.0, 1.0].into_iter().map(|s| Matrix4::from_translation(across * (s * half)) * *goal).collect())
}

/// The stations of a strum hand that plays with the fingers: one grip per string the bass line plays, the first string's
/// placing the elbow. The hand settles on the first string.
pub fn pluck_grips(ctx: &mut Ctx, read: &mut Read, arm: &Arm, h: &Table, card: (&Prop, &Table), pole: Vector3) -> Result<(Grip, mk_ctx::Pluck)> {
    let (p, u) = card;
    let name = arm.m.name.as_str();
    let (specs, how) = strum_specs(ctx, name, arm.side, u, &arm.to_string())?.unwrap_or((Vec::new(), Technique::Fingers));
    if !specs.iter().all(strum::picking) {
        bail!(
            "{arm}: perform.{name}.strum plays with the fingers (technique \"fingers\", the card's default for {}), which plucks \
             the fretting hand's bass line: give every table of this hand rhythm = \"notes\", or technique = \"pick\" to strum",
            p.name.repr()
        );
    }
    let neck = neck_of(p).ok_or_else(|| anyhow!("{arm}: fingerstyle plays the strings of a neck, and {} has none", p.name.repr()))?;
    let notes = picked_notes(ctx, name, arm.side, &p.name, neck, u, &arm.to_string())?;
    let neck = Neck::read(neck)?;
    let clock = ctx.timeline(&specs[0], &format!("perform.{name}.strum"))?;
    let mut strokes = Vec::new();
    for s in &specs {
        let more = strum::plan(s, how, &clock, Some(ctx.duration), Some(&notes), None);
        strokes.extend(more.map_err(|e| anyhow!("perform.{name}.strum ({}): {e}", arm.side.letter()))?);
    }
    strokes.sort_by(|a, b| a.t.total_cmp(&b.t));
    let mut order: Vec<i64> = Vec::new();
    for s in strokes.iter().filter_map(|s| s.string) {
        if !order.contains(&s) {
            order.push(s);
        }
    }
    if order.is_empty() {
        order.push(notes.first().map_or(neck.strings.len() as i64, |n| n.string));
    }
    let hands: Vec<Table> = order
        .iter()
        .rev()
        .map(|s| {
            let mut h = h.clone();
            put_all(&mut h, json!({"technique": "fingers", "string": s}));
            h
        })
        .collect();
    let mut solved = grips(ctx, read, arm, &hands, pole, None)?;
    solved.reverse();
    let digests: Value = solved.iter().map(|g| Value::Object(g.digest.clone())).collect();
    let stations = order.iter().zip(&mut solved).map(|(&s, g)| Ok((s, g.station.take().ok_or_else(|| anyhow!("{arm}: no poses"))?)));
    let pluck = mk_ctx::Pluck { stations: stations.collect::<Result<_>>()?, first: order[0] };
    let mut first = solved.swap_remove(0);
    first.digest.insert("stations".into(), digests);
    Ok((first, pluck))
}

/// Turns the elbow's pole of a hand on a neck or strum grip round the shoulder, about the line to its wrist, the least way
/// (at most [`GRIP_TURN`] degrees) that keeps the arm's twists inside the human range less the moves' margin at every goal
/// of the grip, as the IK will pose them with the chest as it stands in the settled pose. The grip puts the hand, the elbow
/// only turns its arm: a fretting hand down by the nut turns its forearm over past what it can from an elbow hanging under
/// the shoulder. A turn that would bend the wrist past [`ARM_BEND_WARN`] counts against it. Returns the degrees turned.
pub fn turn_pole(ctx: &mut Ctx, arm: &Arm, card: (&Prop, &Table), goals: &[Goal], goal: &Matrix4, pluck: Option<&mk_ctx::Pluck>) -> Result<f64> {
    let mut all: Vec<Matrix4> = goals.iter().map(|g| g.1).collect();
    if kind_of(card.1) == "strum" {
        all.extend(stroke_ends(ctx, arm, card.0, card.1, goal)?);
    }
    all.extend(pluck.into_iter().flat_map(|p| &p.stations).map(|s| s.1.goal));
    let (m, side) = (arm.m, arm.side);
    let flat = |what: &str| anyhow!("{arm}: {what} is flat");
    let own = ctx.sc.world(m.root)?.inverted().ok_or_else(|| flat("her root"))?;
    let Some(rest_arm) = arm_rest(ctx, &m.name, &own)? else { return Ok(0.0) };
    let way = |k: &str| -> Result<DVec3> { Ok(serde_json::from_value::<[f64; 3]>(rest_arm[k].clone())?.into()) };
    let rest_arm = RestArm { upper: way("upper")?, fore: way("fore")?, dir: way("dir")?, palm: way("palm")? };
    let pole = arm.pole(ctx)?;
    let chest = m.bones.need(crate::moves::chest_of(&m.bones))?;
    let [upper, elbow, wrist] = [m.bones.side("arm", side)?, m.bones.side("elbow", side)?, m.bones.side("wrist", side)?];
    let got = settled(&mut ctx.sc, m.arm, &[chest, upper], ctx.start + ctx.settle, &[m.root, pole])?;
    let posed = got.bones(m.arm)?;
    let world = exact(got.matrix_world(m.arm)?[0]);
    let root = got.matrix_world(m.root)?[0].inverted().ok_or_else(|| flat("her root"))?;
    let to_own = exact(root) * world; // the armature's space to her own frame
    let sc = &mut ctx.sc;
    let x = to_own * exact(rest(sc, m.arm, chest)?) * exact(posed.matrix[posed.index(chest)?]).inverse() * world.inverse();
    let head = Vector3::from(posed.head[posed.index(upper)?]);
    let s = x.transform_point3(world.transform_point3(head.into()));
    let ends = |b: &str| -> Result<(DVec3, DVec3)> {
        let b = bone(sc, m.arm, b)?;
        Ok((to_own.transform_point3(b.head_local.into()), to_own.transform_point3(b.tail_local.into())))
    };
    let (e0, (w0, w1)) = (ends(elbow)?.0, ends(wrist)?);
    let (a, b, length) = ((e0 - ends(upper)?.0).length(), (w0 - e0).length(), (w1 - w0).length());
    let r0 = unit3(to_own * exact(rest(sc, m.arm, wrist)?));
    let palm: DVec3 = palm_normal(sc, m, side)?.into();
    let palm = (DMat3::from_mat4(to_own) * (DMat3::from_mat4(world).inverse() * palm)).normalize();
    let hands: Vec<(DVec3, DVec3, DVec3)> = all
        .iter()
        .map(|g| {
            let g = x * exact(*g);
            let r = unit3(g);
            (g.w_axis.truncate() - length * r.y_axis, r.y_axis, r * (r0.transpose() * palm))
        })
        .collect();
    let at = x.transform_point3(got.matrix_world(pole)?[0].translation().into());
    let line = (hands.iter().fold(DVec3::ZERO, |s, h| s + h.0) / hands.len() as f64 - s).normalize();

    let reader = armtwist::Reader::new(&rest_arm, side.right());
    // the worst over the goals of the twists' excess past the margin and the wrist's bend past its own
    let score = |pole: DVec3| {
        let worst = hands.iter().map(|&(wrist, dir, palm)| {
            let elbow = Reach { shoulder: s, wrist, upper: a, fore: b }.pole_elbow(pole);
            let (fore, upper) = reader.twists(&ArmPose { shoulder: s, elbow, wrist, dir, palm, pole: Some(pole) });
            let limits = armtwist::upper_limits(armtwist::elevation(elbow - s, armtwist::DOWN));
            let bend = mv::bend(dir, (wrist - elbow).normalize());
            armtwist::excess(fore, armtwist::FOREARM, super::rig::TWIST_MARGIN)
                + armtwist::excess(upper, limits, super::rig::TWIST_MARGIN)
                + (bend - ARM_BEND_WARN).max(0.0)
        });
        py_round(worst.fold(0.0, f64::max), 1)
    };
    let turned = |deg: i32| s + DMat3::from_axis_angle(line, f64::from(deg).to_radians()) * (at - s);
    let mut turns: Vec<i32> = (-GRIP_TURN..=GRIP_TURN).step_by(GRIP_TURN_STEP).collect();
    turns.sort_by_key(|t| t.abs());
    let scored = turns.into_iter().map(|t| (score(turned(t)), t));
    let (least, best) = scored.reduce(|a, b| if b.0 < a.0 { b } else { a }).expect("a turn");
    if best == 0 || least >= score(at) {
        return Ok(0.0);
    }
    arm.place_pole(ctx, x.inverse().transform_point3(turned(best)))?;
    Ok(f64::from(best))
}

// ------------------------------------------------------------------------------------------------ writing
/// The pen rides the wrist in the solved grip, and the wrist goes where the pen's frame on its track says: a goal on every
/// frame. `wobble` tilts it slowly. With `strokes` the forearm carries the hand along the work and the wrist turns the pen
/// onto each point, and a tip the arm cannot bring to the surface is refused.
pub fn pen_goals(ctx: &mut Ctx, arm: &Arm, h: &Table, pen: &Pen) -> Result<Vec<Goal>> {
    let wrist = arm.m.bones.side("wrist", arm.side)?;
    let frames = ctx.frames();
    let nib: Vec<DVec3> = frames.iter().map(|&f| pen.track.at(f)).collect();
    let wobble = match h.get("wobble") {
        Some(Value::Object(w)) => {
            pt::Wobble { deg: num(w, "deg", 0.0)?, tau: num(w, "tau", 18.0)?, seed: num(w, "seed", 3.0)? as u64 }
        }
        w => pt::Wobble { deg: w.and_then(Value::as_f64).unwrap_or(0.0), tau: 18.0, seed: 3 },
    };
    let turns: Vec<DMat3> = if wobble.deg == 0.0 {
        vec![pen.turn; frames.len()]
    } else {
        pt::tilt_wobble(frames.len(), wobble).into_iter().map(|t| pt::pen_rotation(pen.turn, t)).collect()
    };
    let at = match h.get("strokes").filter(|v| !v.is_null()) {
        None => nib.iter().zip(&turns).map(|(p, r)| pt::pen_frame(*p, *r)).collect(),
        Some(strokes) => {
            let spec = writing::parse(strokes, &format!("{arm}.strokes"))?;
            let heel = writing::heel_path(&nib, ctx.fps, spec.follow, spec.reach);
            let at = writing::pen_frames(&nib, &heel, &turns, &pen.target)?;
            let back = pen.target.inverse();
            let heads: Vec<DVec3> = at.iter().map(|g| (*g * back).w_axis.truncate()).collect();
            let (a, b, c) = (arm.head(ctx, "arm")?, arm.head(ctx, "elbow")?, arm.head(ctx, "wrist")?);
            let length = (b - a).length() + (c - b).length();
            if let Some((i, far)) = writing::first_miss(&heads, pen.shoulder.unwrap_or(a), length, 0.97) {
                let t = ctx.time(frames[i]);
                bail!(
                    "{arm}.strokes: the tip cannot reach mark {} at {t:.2} s: the wrist would be {far:.2} m from the shoulder and \
                     the arm reaches {:.2} m (bring the surface or the marks nearer to her)",
                    writing::mark_at(&spec, t),
                    0.97 * length
                );
            }
            at
        }
    };
    let goals = pt::goals(&at, pen.target, bone(&ctx.sc, arm.m.arm, wrist)?.length);
    attach_to_bone(&mut ctx.sc, pen.prop.root, arm.m.arm, wrist, &Matrix4::from(pen.target))?;
    Ok(frames.into_iter().zip(goals.into_iter().map(Matrix4::from)).collect())
}
