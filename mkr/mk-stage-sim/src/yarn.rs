//! yarn: a thread of yarn between two figures, tied in a bow at one end and wound on a ball at the other (docs/design.md:
//! Yarn; the maths is [`mk_build::yarn`]). The stage runs after everything that moves a figure (stepped, the marionette's
//! threads), so it reads the tie and the ball's place where the figures are on each pose, and keys:
//!
//! - `<name>`: an empty at the world's origin, the parent of the rest (`Yarn` collection);
//! - `<name>_thread`: a bevelled poly curve of [`yn::POINTS`] points from the tie to the ball's side, in world coordinates
//!   (its first point the knot, its last where it leaves the ball: a fuse reads them);
//! - `<name>_ball`: a sphere of radius 1 with strands wound on it, keyed where it is, turned as it pays out, scaled to its
//!   radius;
//! - `<name>_bow`: the bow and the ring it is tied with, keyed on the tie in the tie's frame; a cord's bud and beads
//!
//! each on the poses of its `step` grid (CONSTANT from half a frame before each, as the theatre's), or on every frame
//! without one. Materials: `<name>_yarn` (the thread, the ball, the bow) and `<name>_wind` (the strands on the ball): give
//! them tones with `[[vector.materials]]` rules.
//!
//! Every yarn's objects are made first, then one walk reads what all of them ride, then they are planned side by side and
//! keyed in one write.

use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DVec3};
use mk_base::np::{py_round, rint};
use mk_base::palette;
use mk_base::pyjson::{Repr, from_toml, to_toml};
use mk_base::xf::Vector3;
use mk_build::maths::eased_keys;
use mk_build::ribbon::Target as At;
use mk_build::yarn::{self as yn, Laid, POINTS, STRANDS, Shape, Yarn};
use mk_ctx::mesh::scene_mesh;
use mk_ctx::rig::resolve_bone;
use mk_ctx::{Ctx, Report, Target};
use mk_geo::Mesh;
use mk_kit::nightkit::hexof;
use mk_kit::paper_theatre::{KeyTimes, key_times};
use mk_scene::{CollectionId, Data, Interp, KeyOptions, KeyWrite, MaterialId, ObjectId, Request, Sample, Then};
use rayon::prelude::*;
use serde_json::{Value, json};

/// What the frame of a tie is read off.
enum Rides {
    World,
    Object(ObjectId),
    Bone(ObjectId, String),
}

impl Rides {
    fn read(ctx: &Ctx, of: &At) -> Result<Rides> {
        let member = |name: &str, bone: &str| -> Result<Rides> {
            let m = ctx.cast.get(name).ok_or_else(|| anyhow!("no cast member {}", name.repr()))?;
            Ok(if bone.is_empty() { Rides::Object(m.root) } else { Rides::Bone(m.arm, resolve_bone(&ctx.sc, m.arm, &m.bones, bone)?) })
        };
        let text = |t: &toml::Table, k: &str| t.get(k).and_then(toml::Value::as_str).unwrap_or("").to_owned();
        match of {
            At::Point(_) => Ok(Rides::World),
            At::Name(s) => {
                if let Some(r) = s.strip_prefix("cast:") {
                    let (name, bone) = r.split_once('.').unwrap_or((r, ""));
                    return member(name, bone);
                }
                let (prop, point) = s.split_once(':').unwrap_or((s, ""));
                let Some(p) = ctx.props.get(prop) else { return Ok(Rides::World) };
                let points = p.card.get("use").and_then(Value::as_object).into_iter().flat_map(|u| u.values());
                let ridden = points
                    .filter_map(Value::as_array)
                    .flatten()
                    .filter(|u| u["name"] == point)
                    .find_map(|u| ctx.sc.find(u["object"].as_str()?));
                Ok(Rides::Object(ridden.unwrap_or(p.root)))
            }
            At::Table(t) => {
                if let Some(p) = ctx.props.get(&text(t, "prop")) {
                    return Ok(Rides::Object(p.root));
                }
                let name = text(t, "cast");
                if ctx.cast.contains(&name) { member(&name, &text(t, "bone")) } else { Ok(Rides::World) }
            }
        }
    }

    fn ask(&self, req: &mut Request) {
        match self {
            Rides::World => {}
            Rides::Object(o) => {
                req.world(*o);
            }
            Rides::Bone(arm, bone) => {
                req.world(*arm).bones(*arm, &[bone], true, false, false);
            }
        }
    }

    /// Its unscaled turn in the world on every frame of the walk.
    fn turns(&self, got: &Sample) -> Result<Vec<DMat3>> {
        Ok(match self {
            Rides::World => vec![DMat3::IDENTITY; got.frames.len()],
            Rides::Object(o) => got.matrix_world(*o)?.iter().map(|m| m.to_3x3().normalized().into()).collect(),
            Rides::Bone(arm, bone) => {
                let b = got.bones(*arm)?;
                let c = b.index(bone)?;
                let world = got.matrix_world(*arm)?.iter().enumerate();
                world.map(|(f, w)| (*w * b.frame(f)[c]).to_3x3().normalized().into()).collect()
            }
        })
    }
}

/// A yarn with its objects, waiting for the walk.
struct Made {
    y: Yarn,
    keys: KeyTimes,
    /// The frame each pose shows.
    shown: Vec<i64>,
    from: Target,
    rides: Rides,
    /// What the ball rides, each once.
    at: Vec<(At, Target)>,
    via: Vec<Target>,
    root: ObjectId,
    thread: ObjectId,
    ball: Option<ObjectId>,
    bow: Option<ObjectId>,
    bud: Option<ObjectId>,
    beads: Vec<ObjectId>,
}

impl Made {
    /// Everything of it that is drawn.
    fn objects(&self) -> impl Iterator<Item = ObjectId> {
        [Some(self.thread), self.ball, self.bow, self.bud].into_iter().flatten().chain(self.beads.iter().copied())
    }
}

fn material(ctx: &mut Ctx, name: &str, colour: &str, at: &str) -> Result<MaterialId> {
    let hex = hexof(&ctx.palette, colour)
        .map_err(|e| anyhow!("{at}: colour {}: {e} (palette slots: {})", colour.repr(), slots(ctx)))?;
    let rgb = palette::linear(&hex)?;
    let m = ctx.sc.make_principled(name, rgb, 0.9, 0.0, None)?;
    if let Some(lit) = ctx.sc.lit(m) {
        let mut lit = (**lit).clone();
        let [r, g, b] = rgb.map(|x| f64::from(x as f32));
        lit["settings"]["diffuse_color"] = json!([r, g, b, 1.0]);
        ctx.sc.set_lit(m, lit);
    }
    Ok(m)
}

fn slots(ctx: &Ctx) -> String {
    let mut names: Vec<&str> = ctx.palette.slots().map(|(k, _)| k).collect();
    names.sort_unstable();
    names.join(", ")
}

/// The yarn's objects in `coll`, and what it will read.
fn make(ctx: &mut Ctx, y: Yarn, coll: CollectionId) -> Result<Made> {
    let at = format!("yarn {}", y.name.repr());
    let first = ctx.settled(); // the pose settles over the pre-roll's first frames
    let keys = key_times(first, ctx.end, ctx.frame0 as f64, ctx.fps, y.step, y.step_from)
        .map_err(|e| anyhow!("{at}: {e}"))?;
    let shown = keys.times.iter().map(|t| (rint(ctx.frame0 as f64 + t * ctx.fps) as i64).clamp(first, ctx.end)).collect();
    let mut read = |of: &At, what: &str| -> Result<Target> {
        let v = match of {
            At::Name(s) => json!(s),
            At::Table(t) => from_toml(&toml::Value::Table(t.clone())),
            At::Point(p) => json!(p),
        };
        Target::read(ctx, &v).map_err(|e| anyhow!("{at} {what}: {e}"))
    };
    let from = read(&y.from, "from")?;
    let mut rides: Vec<(At, Target)> = Vec::new();
    for t in yn::ball_rides(&y, &keys.times).into_iter().flat_map(|r| r.0) {
        if !rides.iter().any(|r| r.0 == *t) {
            rides.push((t.clone(), read(t, "ball.at")?));
        }
    }
    let via = y.via.iter().enumerate().map(|(i, v)| read(&v.at, &format!("via[{i}].at"))).collect::<Result<_>>()?;

    let [yarn_name, wind_name] = y.materials();
    let yarn = material(ctx, &yarn_name, y.color.as_deref().unwrap_or("love"), &format!("{at} color"))?;
    let wind = material(ctx, &wind_name, &y.wind, &format!("{at} wind"))?;
    let names = y.names();
    let name = |part: &str| names.iter().find(|n| n.0 == part).map_or("", |n| n.1.as_str());
    let sc = &mut ctx.sc;
    let root = sc.make_empty(name("root"), Some(coll), None)?;
    sc.edit(root).props.0.set("empty_display_size", f64::from(0.05f32));
    let line: Vec<[f64; 4]> = (0..POINTS).map(|i| [0.0, 0.0, -(i as f64) / (POINTS - 1) as f64, 1.0]).collect();
    let thread = sc.make_curve(name("thread"), &[("POLY", &line)], &[Some(yarn)], Some(coll), Some(root))?;
    let Some(Data::Curve(c)) = sc.data(thread) else { bail!("{at}: its thread is no curve") };
    let c = &mut sc.edit(c).props.0;
    c.set("name", name("thread"));
    c.set("dimensions", "3D");
    c.set("fill_mode", "FULL"); // as Blender does with a curve made 3D
    c.set("bevel_depth", f64::from(y.radius as f32));
    c.set("bevel_resolution", 1);
    c.set("use_fill_caps", true);
    let mut mesh = |part: &str, mesh: &Mesh, mats: [MaterialId; 2], turned: bool| -> Result<ObjectId> {
        let (data, roles) = scene_mesh(mesh)?;
        let mats: Vec<_> = roles.iter().map(|&r| Some(mats[usize::from(r == 1)])).collect();
        let o = sc.make_mesh(name(part), data, &mats, [0.0; 3], [0.0; 3], Some(coll), Some(root))?;
        if turned {
            sc.edit(o).rotation_mode = "QUATERNION".into();
        }
        Ok(o)
    };
    let ball = match y.ball.shape {
        Shape::None => None,
        Shape::Yarn => Some(mesh("ball", &yn::ball_mesh(y.radius / (0.5 * y.ball.size), y.seed, STRANDS), [yarn, wind], true)?),
        Shape::Bauble => Some(mesh("ball", &yn::bauble_mesh(), [yarn, wind], true)?),
    };
    let bow = y.bow.as_ref().map(|b| mesh("bow", &yn::bow_mesh(b, y.radius), [yarn; 2], true)).transpose()?;
    let bud = y.bud.as_ref().map(|b| mesh("bud", &yn::bud_mesh(b.size), [yarn; 2], true)).transpose()?;
    let strung = y.beads.as_ref().map(|b| (b.count, yn::bead_mesh(b.size)));
    let (count, bead) = strung.unwrap_or_default();
    let beads = (0..count).map(|k| mesh(&format!("bead{k}"), &bead, [wind; 2], false)).collect::<Result<Vec<_>>>()?;
    for o in [ball, bow, bud].into_iter().flatten().chain(beads.iter().copied()) {
        let o = sc.edit(o);
        o.custom.0.set("mk_form_exempt", "yarn: soft thread wound and tied, no hard form");
        o.custom_defaults.0.set("mk_form_exempt", "");
    }
    Ok(Made { rides: Rides::read(ctx, &y.from)?, y, keys, shown, from, at: rides, via, root, thread, ball, bow, bud, beads })
}

/// One curve's values on a yarn's poses.
struct Track {
    owner: Data,
    path: String,
    index: i32,
    values: Vec<f64>,
}

/// Where a yarn is on its poses (`got`: the walk's rows of them), as its keys and what the report says.
fn plan(m: &Made, curve: Data, got: &Sample) -> Result<(Vec<Track>, Laid)> {
    let ts = &m.keys.times;
    let wide = |t: &Target| -> Result<Vec<DVec3>> { Ok(t.points(got)?.into_iter().map(Vector3::into).collect()) };
    let tied = wide(&m.from)?;
    let turn = m.rides.turns(got)?;
    let at = m.at.iter().map(|(of, t)| Ok((of, wide(t)?))).collect::<Result<Vec<_>>>()?;
    let via = m.via.iter().map(wide).collect::<Result<Vec<_>>>()?;
    let place = |t: &At, i: usize| at.iter().find(|a| a.0 == t).expect("a target of the ball's").1[i];
    let laid = yn::laid(&m.y, ts, &tied, &turn, place, &via);
    let p = &laid.plan;

    let mut out = Vec::with_capacity(3 * POINTS + 12 + 6 * m.beads.len());
    for q in 0..POINTS {
        for c in 0..3 {
            let values = p.points.iter().skip(q).step_by(POINTS).map(|v| v[c]).collect();
            out.push(Track { owner: curve, path: format!("splines[0].points[{q}].co"), index: c as i32, values });
        }
    }
    if let Some(w) = m.y.width.as_ref().filter(|w| !w.is_empty()) {
        out.push(Track { owner: curve, path: "bevel_depth".into(), index: 0, values: eased_keys(ts, w) });
    }
    let mut channels = |o: ObjectId, path: &str, n: usize, at: &dyn Fn(usize, usize) -> f64| {
        out.extend((0..n).map(|c| Track {
            owner: o.into(),
            path: path.into(),
            index: c as i32,
            values: (0..ts.len()).map(|i| at(i, c)).collect(),
        }));
    };
    if let Some(o) = m.ball {
        let turns = yn::quats(&p.rot);
        channels(o, "location", 3, &|i, c| p.ball[i][c]);
        channels(o, "rotation_quaternion", 4, &|i, c| turns[i][c]);
        channels(o, "scale", 3, &|i, _| p.radius[i]);
    }
    if let Some(o) = m.bow {
        let turns = yn::quats(&laid.bow);
        channels(o, "location", 3, &|i, c| tied[i][c]);
        channels(o, "rotation_quaternion", 4, &|i, c| turns[i][c]);
    }
    if let (Some(o), Some(bud)) = (m.bud, &laid.bud) {
        let turns = yn::quats(&turn);
        channels(o, "location", 3, &|i, c| bud[i][c]);
        channels(o, "rotation_quaternion", 4, &|i, c| turns[i][c]);
    }
    if let Some(b) = &m.y.beads {
        let (at, scale) = yn::beads(b, ts, &p.points);
        for (k, &o) in m.beads.iter().enumerate() {
            channels(o, "location", 3, &|i, c| at[i * b.count + k][c]);
            channels(o, "scale", 3, &|i, _| scale[i * b.count + k]);
        }
    }
    Ok((out, laid))
}

/// The frames a yarn's objects are hidden or shown from, outside and inside its `shows` windows.
fn hidden(ctx: &Ctx, y: &Yarn) -> (Vec<f64>, Vec<f64>) {
    let (mut frames, mut values) = (Vec::new(), Vec::new());
    if y.shows.as_ref().is_some_and(|s| !s.is_empty()) {
        for f in ctx.start..=ctx.end {
            let hide = f64::from(!yn::shown(y, ctx.time(f as f64)));
            if values.last() != Some(&hide) {
                frames.push(f as f64);
                values.push(hide);
            }
        }
    }
    (frames, values)
}

fn report(ctx: &Ctx, m: &Made, laid: &Laid) -> Value {
    let (p, ts) = (&laid.plan, &m.keys.times);
    let on: Vec<usize> = (0..ts.len()).filter(|&i| yn::shown(&m.y, ts[i])).collect();
    let on = if on.is_empty() { (0..ts.len()).collect() } else { on };
    let least = |v: &[f64]| on.iter().map(|&i| v[i]).fold(f64::INFINITY, f64::min);
    let most = |v: &[f64]| on.iter().map(|&i| v[i]).fold(f64::NEG_INFINITY, f64::max);
    let span = |v: &[f64]| [py_round(least(v), 3), py_round(most(v), 3)];
    let [yarn, wind] = m.y.materials();
    let names: Vec<&str> = std::iter::once(m.root).chain(m.objects()).map(|o| ctx.sc.name(o)).collect();
    json!({
        "objects": names, "materials": {"yarn": yarn, "wind": wind}, "poses": ts.len(),
        "frames": [m.shown[0], m.shown[ts.len() - 1]], "step": m.y.step,
        "span_m": span(&p.span), "length_m": span(&p.length), "sag_m": span(&p.sag), "paid_m": py_round(most(&p.paid), 3),
        "ball_mm": [py_round(2000.0 * most(&p.radius), 1), py_round(2000.0 * least(&p.radius), 1)], "snaps": p.snaps,
    })
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let entries = match ctx.data.get("yarn") {
        Some(Value::Array(a)) => a.clone(),
        Some(v @ Value::Object(t)) if !t.is_empty() => vec![v.clone()],
        _ => Vec::new(),
    };
    if entries.is_empty() {
        return Ok(out);
    }
    let coll = ctx.sc.make_collection("Yarn", None)?;
    let mut made: Vec<Made> = Vec::with_capacity(entries.len());
    let mut req = Request::new();
    for (i, spec) in entries.iter().enumerate() {
        let spec = to_toml(spec).ok_or_else(|| anyhow!("yarn {i}: expected a table"))?;
        let y = yn::normalize(&spec, i)?;
        if made.iter().any(|m| m.y.name == y.name) {
            bail!("yarn {i}: name {} is given twice", y.name.repr());
        }
        let m = make(ctx, y, coll)?;
        m.from.ask(&mut req);
        m.rides.ask(&mut req);
        m.at.iter().map(|a| &a.1).chain(&m.via).for_each(|t| t.ask(&mut req));
        made.push(m);
    }
    // the walk: every pose of every yarn at once
    let mut frames: Vec<i64> = made.iter().flat_map(|m| m.shown.iter().copied()).collect();
    frames.sort_unstable();
    frames.dedup();
    let got = ctx.sc.sample(&req, &frames.iter().map(|&f| f as f64).collect::<Vec<_>>(), Then::Back)?;
    let sc = &ctx.sc;
    let planned = made
        .par_iter()
        .map(|m| {
            let rows: Vec<usize> = m.shown.iter().map(|f| frames.partition_point(|x| x < f)).collect();
            let curve = sc.data(m.thread).expect("a curve's data");
            plan(m, curve, &got.take(&rows)).map_err(|e| anyhow!("yarn {}: {e}", m.y.name.repr()))
        })
        .collect::<Result<Vec<_>>>()?;
    let hidden: Vec<_> = made.iter().map(|m| hidden(ctx, &m.y)).collect();
    let mut writes = Vec::new();
    let mut last = 0; // where the last yarn's writes start
    for ((m, (tracks, _)), (frames, values)) in made.iter().zip(&planned).zip(&hidden) {
        last = writes.len();
        let options = KeyOptions::interp(if m.keys.held { Interp::Constant } else { Interp::Linear });
        writes.extend(tracks.iter().map(|t| KeyWrite {
            owner: t.owner,
            path: &t.path,
            index: t.index,
            frames: &m.keys.frames,
            values: &t.values,
            options: options.clone(),
        }));
        if !frames.is_empty() {
            writes.extend(m.objects().map(|o| KeyWrite {
                owner: o.into(),
                path: "hide_render",
                index: 0,
                frames,
                values,
                options: KeyOptions::interp(Interp::Constant),
            }));
        }
    }
    // the scene is left as a walk before each yarn leaves it: standing on its frame with the keys of the yarns before
    if last > 0 {
        ctx.sc.key_many(&writes[..last])?;
        ctx.sc.goto(ctx.sc.frame_current())?;
    }
    ctx.sc.key_many(&writes[last..])?;
    drop(writes);
    for (m, (_, laid)) in made.iter().zip(&planned) {
        let said = report(ctx, m, laid);
        ctx.log(format_args!("yarn {} {}", m.y.name, said.repr()));
        out.insert(m.y.name.clone(), said);
    }
    Ok(out)
}
