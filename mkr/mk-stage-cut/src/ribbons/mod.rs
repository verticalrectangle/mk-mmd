//! ribbons: strokes of paint that live in the scene, so the camera moves through them (docs/design.md: Ribbons). Each
//! `[[ribbon]]` becomes an empty `<name>` (the ribbon's frame: the world's, or riding a bone or a prop), whose properties
//! `grow`, `tail` and `thick` are keyed and drive the surface; `<name>_ribbon`, a mesh of its centre line under the node
//! group that makes the surface; and a neon's `<name>_glow`, a round tube of light on the same line.
//!
//! Every ribbon keeps clear of the cast's bodies as posed over the frames it shows; the report says how far it was pushed and
//! the least gap left. Everything read of the scene is read in two walks, one where the ribbons are laid out and one over the
//! frames they show; the ribbons are then laid out side by side.

mod nodes;

use crate::text::{add_record, linear, named};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec3};
use mk_base::np;
use mk_base::palette::Palette;
use mk_base::pyjson::{Repr, from_toml, sorted};
use mk_base::xf::{Matrix4, Vector3};
use mk_build::ribbon::{self as rb, Around, Line, Nozzle, Ride, Route, Squeeze, Style, Target as At};
use mk_build::ribbon_lay::{self as lay, Bodies, Clock, Gap, Near};
use mk_build::lanes;
use mk_ctx::keys::{How, key_prop};
use mk_ctx::prop::vec3;
use mk_ctx::rig::resolve_bone;
use mk_ctx::targets::Target;
use mk_ctx::{Ctx, Report};
use mk_scene::{
    Attribute, AttributeData, CollectionId, Domain, IdRef, MaterialId, MeshData, Object, ObjectId, Request, Sample, Scene, Then, Val,
};
use mkr_solve::geom::{Body, Kind, Shape, Shapes};
use nodes::Surface;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value as Json, json};
use std::collections::{BTreeSet, HashMap};

/// The spread of a glow's fading, as a share of its radius.
const STYLE_HALO: f64 = 0.35;

/// A matrix without its scale.
fn unscaled(m: &Matrix4) -> DMat4 {
    let mut m = DMat4::from(*m);
    for c in [&mut m.x_axis, &mut m.y_axis, &mut m.z_axis] {
        *c /= c.truncate().length().max(1e-12);
    }
    m
}

fn wide(v: Vector3) -> DVec3 {
    DVec3::from_array(v.0.map(f64::from))
}

/// What a ribbon rides.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Rides {
    Object(ObjectId),
    Bone(ObjectId, String),
}

impl Rides {
    fn ask(&self, req: &mut Request) {
        match self {
            Rides::Object(o) => req.world(*o),
            Rides::Bone(arm, bone) => req.world(*arm).bones(*arm, &[bone], true, false, false),
        };
    }

    /// Its unscaled frames on every frame of a walk.
    fn frames(&self, got: &Sample) -> Result<Vec<DMat4>> {
        match self {
            Rides::Object(o) => Ok(got.matrix_world(*o)?.iter().map(unscaled).collect()),
            Rides::Bone(arm, bone) => posed(got, *arm, bone),
        }
    }
}

/// A bone's unscaled frames in the world.
fn posed(got: &Sample, arm: ObjectId, bone: &str) -> Result<Vec<DMat4>> {
    let bones = got.bones(arm)?;
    let i = bones.index(bone)?;
    Ok(got.matrix_world(arm)?.iter().enumerate().map(|(f, w)| unscaled(&(*w * bones.frame(f)[i]))).collect())
}

/// A cast member a reference names, `cast:<name>[.<bone>]` or `{cast, bone}`, and the bone: her place in the cast.
fn member(ctx: &Ctx, of: &At, at: &str) -> Result<Option<(String, Option<String>)>> {
    let (name, bone) = match of {
        At::Name(s) => match s.strip_prefix("cast:") {
            Some(r) => r.split_once('.').unwrap_or((r, "")),
            None => return Ok(None),
        },
        At::Table(t) => match t.get("cast").and_then(toml::Value::as_str) {
            Some(n) => (n, t.get("bone").and_then(toml::Value::as_str).unwrap_or("")),
            None => return Ok(None),
        },
        At::Point(_) => return Ok(None),
    };
    let m = ctx.cast.get(name).ok_or_else(|| {
        let have = if ctx.cast.is_empty() { "none".into() } else { ctx.cast.sorted() };
        anyhow!("{at}: no cast member {} (cast: {have})", name.repr())
    })?;
    let bone = if bone.is_empty() { None } else { Some(resolve_bone(&ctx.sc, m.arm, &m.bones, bone).map_err(|e| anyhow!("{at}: {e}"))?) };
    Ok(Some((name.into(), bone)))
}

fn as_json(t: &At) -> Json {
    match t {
        At::Name(s) => s.as_str().into(),
        At::Table(t) => from_toml(&toml::Value::Table(t.clone())),
        At::Point(p) => json!(p),
    }
}

/// The nozzle a ribbon comes from: a prop's use point.
struct Mouth {
    label: String,
    prop: String,
    ob: ObjectId,
    point: Vector3,
    dir: Option<Vector3>,
    radius: Option<f64>,
}

/// What a ribbon's path goes round or through, read of the tables.
enum Path {
    Orbit { around: Target, root: Option<ObjectId> },
    Spiral { around: Option<Target>, root: Option<ObjectId>, eyes: Option<Target> },
    Swoop(Vec<Through>),
    Fall,
}

enum Through {
    /// A point of a member's own frame.
    Of(ObjectId, Vector3),
    Target(Target),
}

/// A ribbon and what it reads of the scene.
struct Asked {
    r: rb::Ribbon,
    at: String,
    /// The frame it is laid out on.
    frame: f64,
    mouth: Option<Mouth>,
    path: Path,
    rides: Option<Rides>,
    rides_label: String,
    hits: Vec<f64>,
    shown: Vec<i64>,
}

fn mouth(ctx: &Ctx, r: &rb::Ribbon, at: &str) -> Result<Option<Mouth>> {
    let Some(src) = &r.from else { return Ok(None) };
    let p = ctx.props.get(&src.prop).ok_or_else(|| {
        let have = if ctx.props.is_empty() { "none".into() } else { ctx.props.sorted() };
        anyhow!("{at}: from: no prop {} (props: {have})", src.prop.repr())
    })?;
    let uses = || p.card.get("use").and_then(Json::as_object).into_iter().flat_map(|u| u.values()).filter_map(Json::as_array).flatten();
    let Some(u) = uses().find(|u| u["name"] == src.use_point.as_str()) else {
        let have: BTreeSet<&str> = uses().filter_map(|u| u["name"].as_str()).collect();
        bail!("{at}: from: prop {} has no use point {} (it has {})", src.prop.repr(), src.use_point.repr(), sorted(have));
    };
    let own = u.get("point").or(u.get("center")).filter(|v| !v.is_null());
    let own = own.ok_or_else(|| anyhow!("{at}: from: {}.{} has no point", src.prop, src.use_point))?;
    let rider = u["object"].as_str().filter(|o| !o.is_empty()).and_then(|o| ctx.sc.find::<Object>(o));
    let point = if rider.is_some() && u.get("point").is_none() { Vector3::ZERO } else { vec3(own)? };
    Ok(Some(Mouth {
        label: format!("{}.{}", src.prop, src.use_point),
        prop: src.prop.clone(),
        ob: rider.unwrap_or(p.root),
        point,
        dir: u.get("dir").or(u.get("axis")).filter(|v| !v.is_null()).map(vec3).transpose()?,
        radius: u["radius"].as_f64(),
    }))
}

fn target(ctx: &mut Ctx, t: &At, at: &str) -> Result<Target> {
    Target::read(ctx, &as_json(t)).map_err(|e| anyhow!("{at}: {e}"))
}

fn path(ctx: &mut Ctx, r: &rb::Ribbon, at: &str) -> Result<Path> {
    Ok(match &r.path {
        Route::Orbit(o) => {
            let around = target(ctx, &o.around, &format!("{at}: orbit.around"))?;
            let root = member(ctx, &o.around, at)?.and_then(|(n, _)| ctx.cast.get(&n)).map(|m| m.root);
            Path::Orbit { around, root }
        }
        Route::Spiral(s) => {
            let who = member(ctx, &s.around, at)?;
            let bone = who.as_ref().is_some_and(|w| w.1.is_some());
            let around = if bone || who.is_none() { Some(target(ctx, &s.around, &format!("{at}: spiral.around"))?) } else { None };
            let root = who.as_ref().and_then(|(n, _)| ctx.cast.get(n)).map(|m| m.root);
            let eyes = who.map(|(n, _)| Target::read(ctx, &format!("cast:{n}").into())).transpose()?;
            Path::Spiral { around, root, eyes }
        }
        Route::Swoop(s) => {
            let root = match &s.cast {
                None => None,
                Some(n) => Some(ctx.cast.get(n).ok_or_else(|| anyhow!("{at}: swoop.cast: no cast member {}", n.repr()))?.root),
            };
            let mut points = Vec::with_capacity(s.points.len());
            for (i, p) in s.points.iter().enumerate() {
                points.push(match (p, root) {
                    (At::Point(p), Some(root)) => Through::Of(root, Vector3::from(p.map(|x| x as f32))),
                    (p, _) => Through::Target(target(ctx, p, &format!("{at}: swoop.points[{i}]"))?),
                });
            }
            Path::Swoop(points)
        }
        Route::Fall(_) => Path::Fall,
    })
}

/// What a ribbon rides and what a report calls it.
fn rides(ctx: &Ctx, r: &rb::Ribbon, at: &str) -> Result<Option<(Rides, String)>> {
    let of = match &r.ride {
        None | Some(Ride::Around(false)) => return Ok(None),
        Some(Ride::Name(n)) => At::Name(n.clone()),
        Some(Ride::Around(true)) => {
            let own = match &r.path {
                Route::Orbit(o) => Some(o.around.clone()),
                Route::Spiral(s) => Some(s.around.clone()),
                Route::Swoop(s) => s.cast.as_ref().map(|c| At::Name(format!("cast:{c}"))),
                Route::Fall(_) => None,
            };
            let own = own.or(r.from.as_ref().map(|f| At::Name(format!("prop:{}", f.prop))));
            match own {
                Some(At::Name(n)) if n.starts_with("cast:") || n.starts_with("prop:") => At::Name(n),
                Some(At::Table(t)) => At::Table(t),
                _ => bail!(
                    "{at}: ride = true: the path goes round no cast member or prop; name what it rides (\"cast:<name>.<bone>\", \
                     \"prop:<name>\")"
                ),
            }
        }
    };
    if let At::Name(n) = &of
        && let Some(n) = n.strip_prefix("prop:")
    {
        let p = ctx.props.get(n).ok_or_else(|| anyhow!("{at}: ride: no prop {}", n.repr()))?;
        return Ok(Some((Rides::Object(p.root), ctx.sc.name(p.root).into())));
    }
    let Some((name, bone)) = member(ctx, &of, at)? else {
        bail!("{at}: ride = {}: \"cast:<name>[.<bone>]\" or \"prop:<name>\"", as_json(&of).repr());
    };
    let m = ctx.cast.get(&name).expect("a member just found");
    Ok(Some(match bone {
        Some(b) => (Rides::Bone(m.arm, b.clone()), format!("{}:{b}", ctx.sc.name(m.arm))),
        None => (Rides::Object(m.root), ctx.sc.name(m.root).into()),
    }))
}

fn hits(ctx: &Ctx, r: &rb::Ribbon, at: &str) -> Result<Vec<f64>> {
    let Some(p) = &r.pulse else { return Ok(Vec::new()) };
    if let Some(h) = &p.hits {
        return Ok(h.clone());
    }
    let Some(c) = &p.lane else { return Ok(Vec::new()) };
    let file = ctx.data.get("audio").and_then(|a| a.get("hits")).and_then(Json::as_str).filter(|h| !h.is_empty());
    let file = file.ok_or_else(|| anyhow!("{at}: pulse.lane reads the [audio] hits file (write it with `mk timeline hits`)"))?;
    let times = lanes::load(&ctx.path(file)).and_then(|h| lanes::pick(&h, c)).map_err(|e| anyhow!("{at}: pulse: {e}"))?;
    if times.is_empty() {
        bail!("{at}: pulse: lane {} has no hit there (from, to, min_db)", c.lane.repr());
    }
    Ok(times)
}

fn ask(ctx: &mut Ctx, r: rb::Ribbon, clock: &Clock) -> Result<Asked> {
    let at = format!("ribbon {}", r.name.repr());
    let mouth = mouth(ctx, &r, &at)?;
    let path = path(ctx, &r, &at)?;
    let (rides, rides_label) = rides(ctx, &r, &at)?.map_or((None, String::new()), |(r, l)| (Some(r), l));
    let shown = lay::frames(&r, clock).collect();
    Ok(Asked { frame: clock.frame(r.at), hits: hits(ctx, &r, &at)?, r, at, mouth, path, rides, rides_label, shown })
}

impl Asked {
    /// Adds what laying it out reads.
    fn request(&self, req: &mut Request) {
        if let Some(m) = &self.mouth {
            req.world(m.ob);
        }
        if let Some(r) = &self.rides {
            r.ask(req);
        }
        let root = |req: &mut Request, r: &Option<ObjectId>| {
            r.iter().for_each(|o| {
                req.world(*o);
            })
        };
        match &self.path {
            Path::Orbit { around, root: r } => {
                around.ask(req);
                root(req, r);
            }
            Path::Spiral { around, root: r, eyes } => {
                around.iter().chain(eyes).for_each(|t| t.ask(req));
                root(req, r);
            }
            Path::Swoop(points) => points.iter().for_each(|p| match p {
                Through::Of(o, _) => {
                    req.world(*o);
                }
                Through::Target(t) => t.ask(req),
            }),
            Path::Fall => {}
        }
    }

    /// Where it goes, from the walk over the frames ribbons are laid out on.
    fn around(&self, got: &Sample) -> Result<Around> {
        let of = |t: &Target| -> Result<DVec3> {
            match t {
                // a walk that reads nothing has no frame
                Target::Fixed(p) => Ok(wide(*p)),
                t => Ok(wide(t.points(got).map_err(|e| anyhow!("{}: {e}", self.at))?[0])),
            }
        };
        let turn = |root: &Option<ObjectId>| -> Result<DMat3> {
            Ok(match root {
                Some(o) => lay::axes(DMat3::from_mat4(unscaled(&got.matrix_world(*o)?[0]))),
                None => DMat3::IDENTITY,
            })
        };
        Ok(match &self.path {
            Path::Orbit { around, root } => Around::Orbit { center: of(around)?, axes: turn(root)? },
            Path::Spiral { around, root, eyes } => {
                let stands = root.map(|o| got.matrix_world(o).map(|m| wide(m[0].translation()))).transpose()?;
                let axis = match (around, stands) {
                    (Some(t), _) => of(t)?,
                    (None, Some(p)) => p,
                    (None, None) => bail!("{}: nothing to go round", self.at),
                };
                let floor = stands.map_or(axis.z, |p| p.z);
                let top = eyes.as_ref().map(of).transpose()?.map_or(1.8, |e| e.z - floor + 0.25);
                Around::Spiral { base: DVec3::new(axis.x, axis.y, floor), axes: turn(root)?, top }
            }
            Path::Swoop(points) => {
                let one = |p: &Through| match p {
                    Through::Of(o, p) => Ok(wide(got.matrix_world(*o)?[0] * *p)),
                    Through::Target(t) => of(t),
                };
                Around::Swoop(points.iter().map(one).collect::<Result<_>>()?)
            }
            Path::Fall => Around::Fall,
        })
    }
}

/// The cast's collision bodies and what the ribbons ride, on the frames they show.
struct Crowd {
    shapes: Shapes,
    /// Of each shape: whose it is, and what a report calls it.
    owners: Vec<(String, String)>,
    /// By frame, the shapes in the world, and the ball round each: its middle and radius.
    world: HashMap<i64, (Vec<Shape>, Vec<[f64; 4]>)>,
    rides: HashMap<Rides, HashMap<i64, DMat4>>,
}

/// A ball round a shape, a hair larger.
fn ball(s: &Shape) -> [f64; 4] {
    let c = DVec3::from_array(s.c);
    // only a capsule has its other end kept in the world
    let m = if s.kind == Kind::Capsule { 0.5 * (c + DVec3::from_array(s.b)) } else { c };
    [m.x, m.y, m.z, s.bound() + s.rnd + 1e-9]
}

/// The crowd as one ribbon sees it.
struct Seen<'a> {
    crowd: &'a Crowd,
    /// The shapes it keeps clear of.
    counts: Vec<bool>,
    rides: Option<&'a HashMap<i64, DMat4>>,
}

impl Bodies for Seen<'_> {
    fn near(&self, frame: i64, at: &[DVec3], radius: &[f64]) -> Vec<Near> {
        let (shapes, balls) = &self.crowd.world[&frame];
        // the body nearest to a point is most often the nearest to the next
        let mut last = self.counts.iter().position(|c| *c);
        at.iter().zip(radius).map(|(p, r)| {
            let p = p.to_array();
            let mut best = Near { depth: f64::NEG_INFINITY, out: DVec3::ZERO, body: None };
            let meet = |i: usize, best: &mut Near| {
                let (depth, out) = shapes[i].depth(p, *r);
                // of two as deep the first counts
                if depth > best.depth || (depth == best.depth && best.body.is_some_and(|b| i < b)) {
                    *best = Near { depth, out: DVec3::from_array(out), body: Some(i) };
                }
            };
            if let Some(i) = last {
                meet(i, &mut best);
            }
            for (i, [x, y, z, ball]) in balls.iter().enumerate() {
                // no point is deeper in a body than in the ball round it: far bodies go by their balls
                let spare = ball + r - best.depth;
                let far = (p[0] - x).powi(2) + (p[1] - y).powi(2) + (p[2] - z).powi(2);
                if spare >= 0.0 && far <= spare * spare && self.counts[i] {
                    meet(i, &mut best);
                }
            }
            last = best.body.or(last);
            best
        }).collect()
    }

    fn ride(&self, frame: i64) -> DMat4 {
        self.rides.map_or(DMat4::IDENTITY, |r| r[&frame])
    }
}

impl Crowd {
    fn new(ctx: &mut Ctx, members: &BTreeSet<String>) -> Result<Crowd> {
        let mut shapes = Shapes::default();
        let mut without = Vec::new();
        for name in members {
            let m = ctx.cast.get(name).expect("checked before");
            let bodies = m.rig.as_ref().and_then(|r| r.get("bodies")).filter(|b| b.as_array().is_some_and(|b| !b.is_empty()));
            match bodies {
                Some(b) => shapes.add_model(&Vec::<Body>::deserialize(b)?, ctx.sc.name(m.arm), &BTreeSet::new()),
                None => without.push(name.clone()),
            }
        }
        shapes.finish();
        let named: HashMap<String, String> = ctx.cast.iter().map(|(n, m)| (ctx.sc.name(m.arm).to_owned(), n.to_owned())).collect();
        let owners = shapes.items.iter().map(|s| {
            let (_, arm, bone) = &shapes.sources[s.src];
            let who = named.get(arm).unwrap_or(arm);
            (who.clone(), format!("{who}:{bone}"))
        }).collect();
        for n in without {
            ctx.warn(format_args!("ribbons: cast member {} has no collision bodies (rig.json): ribbons are not kept clear of it", n.repr()));
        }
        Ok(Crowd { shapes, owners, world: HashMap::new(), rides: HashMap::new() })
    }

    /// One walk over every frame a ribbon that keeps clear shows on.
    fn walk(&mut self, sc: &mut Scene, asked: &[Asked]) -> Result<()> {
        let careful = || asked.iter().filter(|a| a.r.clear.is_some());
        let frames: Vec<i64> = careful().flat_map(|a| a.shown.iter().copied()).collect::<BTreeSet<_>>().into_iter().collect();
        if frames.is_empty() || self.shapes.items.is_empty() {
            return Ok(());
        }
        let mut req = Request::new();
        let mut sources = Vec::with_capacity(self.shapes.sources.len());
        for (_, arm, bone) in &self.shapes.sources {
            let arm = sc.get::<Object>(arm)?;
            req.world(arm).bones(arm, &[bone], true, false, false);
            sources.push((arm, bone));
        }
        let riding: Vec<&Rides> = careful().filter_map(|a| a.rides.as_ref()).collect();
        riding.iter().for_each(|r| r.ask(&mut req));
        let at: Vec<f64> = frames.iter().map(|f| *f as f64).collect();
        let got = sc.sample(&req, &at, Then::Back)?;
        let poses: Vec<Vec<DMat4>> = sources.par_iter().map(|(arm, bone)| posed(&got, *arm, bone)).collect::<Result<_>>()?;
        self.world = frames.par_iter().enumerate().map(|(k, f)| {
            let turned: Vec<([f64; 9], [f64; 3])> = poses.iter().map(|p| {
                let m = &p[k];
                let r = DMat3::from_mat4(*m).transpose().to_cols_array();
                (r, m.w_axis.truncate().to_array())
            }).collect();
            let shapes: Vec<Shape> = self.shapes.items.iter().map(|s| s.world(&turned[s.src].0, turned[s.src].1)).collect();
            let balls = shapes.iter().map(ball).collect();
            (*f, (shapes, balls))
        }).collect();
        for r in riding {
            if !self.rides.contains_key(r) {
                self.rides.insert(r.clone(), frames.iter().copied().zip(r.frames(&got)?).collect());
            }
        }
        Ok(())
    }

    fn seen(&self, a: &Asked) -> Seen<'_> {
        let of = a.r.clear.as_ref().and_then(|c| c.cast.as_ref());
        Seen {
            crowd: self,
            counts: self.owners.iter().map(|(who, _)| of.is_none_or(|l| l.contains(who))).collect(),
            rides: a.rides.as_ref().and_then(|r| self.rides.get(r)),
        }
    }
}

/// A ribbon laid out.
struct Laid {
    line: Line,
    width: f64,
    thickness: f64,
    thick: Vec<(f64, f64)>,
    /// The radius that holds the surface round each point.
    radius: Vec<f64>,
    /// Where what it rides was on the frame it was laid out on.
    rest: DMat4,
    clear: Option<(mk_build::ribbon::Pushed, Option<Gap>)>,
}

fn lay_out(a: &Asked, got: &Sample, crowd: &Crowd, clock: &Clock) -> Result<Laid> {
    let r = &a.r;
    let mut nozzle = None;
    let mut mouth_radius = None;
    if let Some(m) = &a.mouth {
        let w = got.matrix_world(m.ob)?[0];
        let s = w.to_scale();
        let mean = np::mean(&s.0.map(f64::from));
        if m.dir.is_none() && matches!(r.path, Route::Fall(_)) {
            bail!("{}: from {}: the use point has no direction to fall out along", a.at, m.prop);
        }
        nozzle = Some(Nozzle { at: wide(w * m.point), dir: m.dir.map(|d| wide((w.to_3x3() * d).normalized())) });
        mouth_radius = m.radius.map(|x| x * mean).filter(|x| *x != 0.0);
    }
    let width = r.width.or(mouth_radius.map(|x| 2.0 * x)).unwrap_or(r.style.defaults().width);
    let [width, thickness, ds] = rb::sizes(r, width);
    let rest = a.rides.as_ref().map(|x| x.frames(got).map(|f| f[0])).transpose()?.unwrap_or(DMat4::IDENTITY);
    let mut line = rb::centre_line(r, &a.around(got)?, nozzle, width, ds).map_err(|e| anyhow!("{}: {e}", a.at))?;
    let thick = r.pulse.as_ref().map_or_else(Vec::new, |p| rb::pulse_keys(&a.hits, p.gain, p.attack, p.decay));
    let fattest = thick.iter().map(|k| k.1).fold(1.0, f64::max);
    let round = |line: &Line| -> Vec<f64> { line.wscale.iter().map(|w| rb::envelope(r, width, *w, 1.0)).collect() };
    let mut radius = round(&line);
    let mut clear = None;
    if let Some(c) = r.clear.as_ref().filter(|_| !crowd.shapes.items.is_empty() && !a.shown.is_empty()) {
        let seen = crowd.seen(a);
        let fat: Vec<f64> = radius.iter().map(|x| x * fattest).collect();
        let pushed = lay::keep_clear(r, &mut line, &fat, c.margin, ds, &seen, rest, &a.shown, clock).map_err(|e| anyhow!("{}: {e}", a.at))?;
        radius = round(&line);
        clear = Some((pushed, lay::least_gap(r, &line, &radius, &thick, &seen, rest, &a.shown, clock)));
    }
    Ok(Laid { line, width, thickness, thick, radius, rest, clear })
}

/// The centre line as a mesh object under the ribbon's node group, whose inputs follow the root's properties.
#[allow(clippy::too_many_arguments)]
fn surface(sc: &mut Scene, name: &str, mesh: MeshData, group: &str, materials: &[MaterialId], coll: CollectionId, root: ObjectId, shadow: bool) -> Result<ObjectId> {
    let slots: Vec<Option<MaterialId>> = materials.iter().copied().map(Some).collect();
    let data = sc.make_mesh_data(name, mesh, &slots)?;
    let ob = sc.make_object(name, Some(data.into()), Some(coll), Some(root))?;
    sc.edit(ob).props.0.set("visible_shadow", shadow);
    let tree = IdRef { id_type: "NODETREE".into(), name: group.into(), library: None };
    let modifier = sc.add_modifier(ob, "Ribbon", "NODES", |m| {
        m.props.0.set("node_group", Val::from(tree));
        for (_, id, rest) in nodes::INPUTS {
            m.custom.0.set(id, rest);
            m.custom_defaults.0.set(id, rest);
            m.custom_ranges.insert(id.into(), [-f64::from(f32::MAX), f64::from(f32::MAX)]);
            for (k, v) in [("use_attribute", Val::from(false)), ("attribute_name", Val::from(""))] {
                m.custom.0.set(&format!("{id}_{k}"), v.clone());
                m.custom_defaults.0.set(&format!("{id}_{k}"), v);
            }
        }
    })?;
    for (key, id, _) in nodes::INPUTS {
        let key = key.to_lowercase();
        let from = format!("[\"{key}\"]");
        sc.drive(ob, &format!("modifiers[\"{modifier}\"][\"{id}\"]"), 0, "AVERAGE", "", &[(&key, root.into(), &from)])?;
    }
    Ok(ob)
}

/// The records of a ribbon's materials and node groups: the surface's, then a glow's.
struct Painted {
    materials: Vec<(String, Json)>,
    group: (String, Json),
    glow: Option<((String, Json), (String, Json))>,
}

fn paint(palette: &Palette, a: &Asked, l: &Laid) -> Result<Painted> {
    let r = &a.r;
    let name = &r.name;
    let colour = |c: &str| {
        linear(palette, c).map_err(|e| {
            let slots = palette.slots().map(|s| s.0).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join(", ");
            anyhow!("{}: colour {}: {e} (palette slots: {slots})", a.at, c.repr())
        })
    };
    let own = || colour(r.color.as_deref().unwrap_or_default());
    let glow = r.glow.unwrap_or(rb::GLOW);
    let record = |m: mk_mat::material::Material| {
        let json = m.json();
        (m.name, json)
    };
    let materials: Vec<(String, Json)> = match r.style {
        Style::Toothpaste => {
            let stripes = r.stripes.clone().unwrap_or_else(|| rb::STRIPES.map(String::from).to_vec());
            let one = |(i, c): (usize, &String)| Ok(record(nodes::paste(&format!("{name}_stripe{i}"), colour(c)?)));
            stripes.iter().enumerate().map(one).collect::<Result<_>>()?
        }
        Style::Crayon => vec![record(nodes::crayon(&format!("{name}_crayon"), own()?, l.width))],
        Style::Neon => vec![record(nodes::neon(&format!("{name}_neon"), own()?, glow))],
    };
    // the surface's rings, denser at the domes
    let spacing = f64::min(0.01, l.width / 4.0);
    let tree = |name: &str, s: Surface, materials: &[(String, Json)]| {
        let group = format!("mk_ribbon_{name}");
        let names: Vec<&str> = materials.iter().map(|m| m.0.as_str()).collect();
        let record = nodes::tree(&group, &s, &names);
        (group, record)
    };
    let surface = Surface { style: Some(r.style), half: 0.5 * l.width, aspect: l.thickness / l.width, spacing };
    let group = tree(name, surface, &materials);
    let glow = r.halo.as_ref().map(|h| {
        let name = format!("{name}_glow");
        let m = record(nodes::halo(&name, own()?, glow * h.strength));
        let shell = Surface { style: None, half: h.size * 0.5 * l.width, aspect: 1.0, spacing: spacing * 2.0 };
        let group = tree(&name, shell, std::slice::from_ref(&m));
        Ok::<_, anyhow::Error>((m, group))
    }).transpose()?;
    Ok(Painted { materials, group, glow })
}

/// The root, the surface and a neon's glow; the root and the objects' names.
fn build(ctx: &mut Ctx, coll: CollectionId, a: &Asked, l: &Laid, paint: Painted) -> Result<(ObjectId, Vec<String>)> {
    let r = &a.r;
    let name = &r.name;
    let (surface_name, glow_name) = (format!("{name}_ribbon"), format!("{name}_glow"));
    for n in [name, &surface_name, &glow_name] {
        if ctx.sc.find::<Object>(n).is_some() {
            bail!("{}: an object {} exists already (ribbon names must be new)", a.at, n.repr());
        }
    }
    let root = ctx.sc.make_object(name, None, Some(coll), None)?;
    ctx.sc.edit(root).props.0.set("empty_display_size", 0.15);
    let (p, f) = lay::local(&l.line, l.rest);
    if let Some(rides) = &a.rides {
        let (target, bone) = match rides {
            Rides::Object(o) => (*o, ""),
            Rides::Bone(o, b) => (*o, b.as_str()),
        };
        let target = ctx.sc.name(target).to_owned();
        ctx.sc.add_constraint(root, "CHILD_OF", |c| {
            c.name = "mk_ribbon_ride".into();
            c.target = Some(target);
            c.subtarget = bone.into();
            for k in ["use_scale_x", "use_scale_y", "use_scale_z"] {
                c.props.0.set(k, false);
            }
            let one: [f64; 16] = std::array::from_fn(|i| if i % 5 == 0 { 1.0 } else { 0.0 });
            c.props.0.set("inverse_matrix", Val::from(json!(one)));
            c.props.0.set("set_inverse_pending", false);
        })?;
    }
    let o = ctx.sc.edit(root);
    for (k, v) in [("grow", 0.0), ("tail", 0.0), ("thick", 1.0)] {
        named(o, k, v);
        o.custom_ranges.insert(k.into(), [0.0, f64::from(f32::MAX)]);
    }
    let kept: Vec<f64> = p.iter().zip(&l.radius).flat_map(|(p, r)| [p.x, p.y, p.z, *r]).collect();
    named(o, "mk_ribbon", Val::from(json!(kept)));

    let mut mesh = MeshData::from_edges(
        p.iter().map(|p| p.as_vec3().to_array()).collect(),
        (1..p.len() as u32).map(|i| [i - 1, i]).collect(),
    );
    let narrow = |v: &[f64]| AttributeData::Float(v.iter().map(|x| *x as f32).collect());
    let facing = AttributeData::Vector(f.iter().map(|f| f.as_vec3().to_array()).collect());
    for (name, data) in [("mk_f", facing), ("mk_w", narrow(&l.line.wscale)), ("mk_s", narrow(&l.line.s))] {
        mesh.attributes.push(Attribute { name: name.into(), domain: Domain::Point, data });
    }

    let materials: Vec<MaterialId> = paint.materials.into_iter().map(|(n, m)| add_record(ctx, &n, m)).collect::<Result<_>>()?;
    let shell = paint.glow.map(|g| (g, mesh.clone()));
    let (group, tree) = paint.group;
    ctx.sc.set_node_group(&group, tree);
    surface(&mut ctx.sc, &surface_name, mesh, &group, &materials, coll, root, r.shadow)?;
    let mut made = vec![surface_name];
    if let Some((((n, m), (group, tree)), mesh)) = shell {
        let m = add_record(ctx, &n, m)?;
        ctx.sc.set_node_group(&group, tree);
        surface(&mut ctx.sc, &glow_name, mesh, &group, &[m], coll, root, false)?;
        made.push(glow_name);
    }
    Ok((root, made))
}

/// The keys of the draw, the retract or chase, the pulses, and what the ribbon squeezes; the report's part.
fn keys(ctx: &mut Ctx, a: &Asked, l: &Laid, root: ObjectId, out: &mut Map<String, Json>) -> Result<()> {
    let r = &a.r;
    let rows = rb::clock_keys(r, ctx.fps, ctx.frame0);
    let frames: Vec<f64> = rows.iter().map(|k| k.0 as f64).collect();
    let column = |f: fn(&(i64, f64, f64)) -> f64| rows.iter().map(f).collect::<Vec<f64>>();
    key_prop(&mut ctx.sc, root, "[\"grow\"]", 0, &frames, &column(|k| k.1), How::LINEAR)?;
    if r.chase.is_some() {
        key_prop(&mut ctx.sc, root, "[\"tail\"]", 0, &frames, &column(|k| k.2), How::LINEAR)?;
    }
    let at = |ctx: &Ctx, t: [f64; 2]| json!(t.map(|t| np::py_round(ctx.frame(t), 2)));
    for (k, v) in [("draw", Some(r.draw)), ("retract", r.retract), ("chase", r.chase)] {
        if let Some(v) = v {
            out.insert(k.into(), at(ctx, v));
        }
    }
    if !l.thick.is_empty() {
        let (f, v): (Vec<f64>, Vec<f64>) = l.thick.iter().map(|k| (ctx.frame(k.0), k.1)).unzip();
        key_prop(&mut ctx.sc, root, "[\"thick\"]", 0, &f, &v, How::LINEAR)?;
        out.insert("pulses".into(), a.hits.len().into());
    }
    let Some(m) = a.mouth.as_ref().filter(|_| r.squeeze != Some(Squeeze::Said(false))) else { return Ok(()) };
    let prop = ctx.props.get(&m.prop).expect("found before").root;
    if !ctx.sc[prop].custom.0.contains_key("squeeze") {
        if r.squeeze.is_some() {
            bail!("{}: squeeze: prop {} has no `squeeze` property (its card's params)", a.at, m.prop.repr());
        }
        return Ok(());
    }
    let [lo, hi] = match r.squeeze {
        Some(Squeeze::Range(v)) => v,
        _ => [0.0, 1.0],
    };
    let (f, v): (Vec<f64>, Vec<f64>) = rb::squeeze_keys(r, lo, hi).iter().map(|k| (ctx.frame(k.0), k.1)).unzip();
    key_prop(&mut ctx.sc, prop, "[\"squeeze\"]", 0, &f, &v, How::BEZIER)?;
    out.insert("squeeze".into(), format!("{}.squeeze", m.prop).into());
    Ok(())
}

fn report(ctx: &mut Ctx, a: &Asked, l: &Laid, crowd: &Crowd) -> Map<String, Json> {
    let r = &a.r;
    let mut out = Map::new();
    let mut put = |k: &str, v: Json| {
        out.insert(k.into(), v);
    };
    put("style", json!(r.style));
    put("path", json!(r.path)["kind"].clone());
    put("width", np::py_round(l.width, 4).into());
    if r.style != Style::Toothpaste {
        put("thickness", np::py_round(l.thickness, 4).into());
    }
    if let Some(m) = &a.mouth {
        put("from", m.label.as_str().into());
    }
    if a.rides.is_some() {
        put("ride", a.rides_label.as_str().into());
    }
    if let (Some((pushed, gap)), Some(c)) = (&l.clear, &r.clear) {
        let mm = |v: f64| np::py_round(v * 1000.0, 1);
        let body = gap.and_then(|g| g.body).map(|b| crowd.owners[b].1.clone());
        put("clear", json!({
            "margin": c.margin, "pushed_points": pushed.points, "moved_mm": mm(pushed.moved_m), "rounds": pushed.rounds,
            "least_gap_mm": gap.map(|g| mm(g.gap)), "at_frame": gap.map(|g| g.frame), "body": body, "frames": a.shown.len(),
        }));
        if let Some(g) = gap.filter(|g| g.gap < 0.0) {
            ctx.warn(format_args!(
                "{}: {:.0} mm into {} at frame {} (bodies on both sides closer than it is fat: move the path or make it thinner)",
                a.at, -g.gap * 1000.0, body.unwrap_or_default(), g.frame
            ));
        }
    }
    out
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    let project = ctx.project.clone();
    let specs: Vec<&toml::Value> = match project.data.get("ribbon") {
        None => return Ok(out),
        Some(toml::Value::Array(l)) => l.iter().collect(),
        Some(t @ toml::Value::Table(_)) => vec![t],
        Some(_) => bail!("[[ribbon]]: expected an array of tables"),
    };
    if specs.is_empty() {
        return Ok(out);
    }
    let mut checked = Vec::with_capacity(specs.len());
    for (i, s) in specs.into_iter().enumerate() {
        let place = format!("ribbon {i}");
        let named = s.get("name").is_some_and(mk_base::table::truthy);
        checked.push(rb::check(s, (!named).then_some(place.as_str()))?);
    }
    let mut seen = BTreeSet::new();
    for r in &checked {
        if !seen.insert(&r.name) {
            bail!("ribbon {}: two [[ribbon]] entries of that name", r.name.repr());
        }
        let missing: BTreeSet<&str> = r.clear.iter().flat_map(|c| &c.cast).flatten().filter(|n| !ctx.cast.contains(n)).map(String::as_str).collect();
        if !missing.is_empty() {
            let have = if ctx.cast.is_empty() { "none".into() } else { ctx.cast.sorted() };
            bail!("ribbon {}: clear.cast: no cast member {} (cast: {have})", r.name.repr(), sorted(missing));
        }
    }
    let all: Vec<String> = ctx.cast.names().map(String::from).collect();
    let members: BTreeSet<String> = checked.iter().filter_map(|r| r.clear.as_ref()).flat_map(|c| c.cast.as_ref().unwrap_or(&all)).cloned().collect();
    let mut crowd = Crowd::new(ctx, &members)?;
    let clock = Clock { frame0: ctx.frame0 as f64, fps: ctx.fps, start: ctx.start, end: ctx.end };
    let asked: Vec<Asked> = checked.into_iter().map(|r| ask(ctx, r, &clock)).collect::<Result<_>>()?;

    // one walk over the frames they are laid out on, one over those they show
    let mut frames: Vec<f64> = asked.iter().map(|a| a.frame).collect();
    frames.sort_by(|a, b| np::order(*a, *b));
    frames.dedup();
    let mut req = Request::new();
    asked.iter().for_each(|a| a.request(&mut req));
    let got = if req.is_empty() { None } else { Some(ctx.sc.sample(&req, &frames, Then::Back)?) };
    crowd.walk(&mut ctx.sc, &asked)?;
    let palette = &ctx.palette;
    let laid: Vec<(Laid, Painted)> = asked.par_iter().map(|a| {
        let row = frames.partition_point(|f| *f < a.frame);
        let mine = got.as_ref().map_or_else(Sample::default, |g| g.take(&[row]));
        let l = lay_out(a, &mine, &crowd, &clock)?;
        let p = paint(palette, a, &l)?;
        Ok((l, p))
    }).collect::<Result<_>>()?;

    let coll = ctx.sc.make_collection("Ribbons", None)?;
    for (a, (l, paint)) in asked.iter().zip(laid) {
        let l = &l;
        let (root, made) = build(ctx, coll, a, l, paint)?;
        let mut row = report(ctx, a, l, &crowd);
        keys(ctx, a, l, root, &mut row)?;
        let long = np::py_round(l.line.s[l.line.s.len() - 1], 3);
        row.insert("points".into(), l.line.p.len().into());
        row.insert("length_m".into(), long.into());
        row.insert("objects".into(), made.into());
        ctx.log(format_args!(
            "ribbon {} {} {} {long} m {} points",
            a.r.name, row["style"].as_str().unwrap_or(""), row["path"].as_str().unwrap_or(""), l.line.p.len()
        ));
        out.insert(a.r.name.clone(), row.into());
    }
    // the ribbons made are evaluated where the scene stands
    let now = ctx.sc.frame_current();
    ctx.sc.goto(now)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mkr_solve::geom::Solid;

    /// A far body is passed over by the ball round it: the nearest must still be the one a look at every body finds.
    #[test]
    fn the_nearest_body_is_the_nearest_of_all() {
        let mut shapes = Shapes::default();
        let solids: Vec<Solid> = (0..24).map(|i| {
            let at = [(i * 7 % 11) as f64 * 0.3, (i * 5 % 13) as f64 * 0.25, (i * 3 % 7) as f64 * 0.4];
            let m = [[0.6, -0.8, 0.0, at[0]], [0.8, 0.6, 0.0, at[1]], [0.0, 0.0, 1.0, at[2]], [0.0, 0.0, 0.0, 1.0]];
            match i % 3 {
                0 => Solid::Sphere { c: at, R: 0.1 },
                1 => Solid::Capsule { a: at, b: [at[0] + 0.4, at[1], at[2] + 0.2], R: 0.05 },
                _ => Solid::Box { M: m, half: [0.3, 0.05, 0.1], rnd: 0.03 },
            }
        }).collect();
        for (i, s) in solids.iter().enumerate() {
            let label = mkr_solve::geom::Label { tag: String::new(), model: None, families: None };
            shapes.add(s, &("bone".into(), "arm".into(), format!("b{i}")), label);
        }
        shapes.finish();
        // away from where they rest, turned about z
        let turn = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let world: Vec<Shape> = shapes.items.iter().map(|s| s.world(&turn, [5.0, -2.0, 1.0])).collect();
        let balls = world.iter().map(ball).collect();
        let n = world.len();
        let crowd = Crowd { shapes, owners: Vec::new(), world: HashMap::from([(1, (world.clone(), balls))]), rides: HashMap::new() };
        let seen = Seen { crowd: &crowd, counts: (0..n).map(|i| i % 5 != 0).collect(), rides: None };
        let at: Vec<DVec3> = (0..200).map(|i| DVec3::new(2.0 + (i % 17) as f64 * 0.2, -2.0 + (i % 23) as f64 * 0.17, 0.8 + (i % 13) as f64 * 0.2)).collect();
        for (p, near) in at.iter().zip(seen.near(1, &at, &[0.02; 200])) {
            let all = (0..n).filter(|i| i % 5 != 0).map(|i| world[i].depth(p.to_array(), 0.02).0);
            assert_eq!(near.depth, all.fold(f64::NEG_INFINITY, f64::max), "at {p}");
        }
    }
}
