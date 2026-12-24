//! The props stage's placement rules (docs/design.md: Placement), the scene's side of [`mk_build::place`].
//!
//! `[[prop]] place = {on, at, facing, align, clear, avoid, distance, bearing, seed}` and `[[scatter]]` are read here;
//! footprints, overlap, alignment, facing, near and scatter are that module's. This one gathers what the maths needs
//! (surfaces from cards and their owners' matrices, footprints from bounds, prisms of what is placed already, targets) and
//! writes the result back as the prop root's world matrix. Grade A.

use crate::ctx::Ctx;
use crate::prop::Prop;
use crate::rig::children_recursive;
use crate::{Table, targets};
use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec2, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, sorted};
use mk_base::xf::{Axis, Matrix4, Vector3, many};
use mk_build::place::{self as pl, Cut, Facing, Footprint, Front, Layer, Near, Placement, Prism, Rule, Scatter, Spot, Surface};
use mk_scene::{ObjectId, Scene, Val};
use serde_json::Value;

const PLACE_KEYS: [&str; 9] = ["on", "at", "facing", "align", "clear", "avoid", "seed", "distance", "bearing"];
const SCATTER_KEYS: [&str; 12] =
    ["name", "props", "on", "count", "region", "min_dist", "yaw", "seed", "clear", "avoid", "slots", "card_extra"];
/// Metres kept to other props and to the edge.
const CLEAR: f64 = 0.02;

fn shown(sc: &Scene, ob: ObjectId) -> bool {
    let o = &sc[ob];
    let collider = matches!(o.custom.0.get("mk_collider"), Some(v) if !matches!(v, Val::Null | Val::Bool(false) | Val::Int(0)));
    matches!(o.kind.as_str(), "MESH" | "CURVE" | "FONT" | "SURFACE" | "META") && !collider && !o.hide_render
}

fn inverse(m: Matrix4) -> Result<Matrix4> {
    m.inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

/// The lowest and highest corner of the visible geometry under `root`, in the root's own frame: what is rendered and not a
/// collider's shape. Nothing visible: zero, at its origin.
pub fn local_bounds(sc: &mut Scene, root: ObjectId) -> Result<(DVec3, DVec3)> {
    sc.update()?;
    let inv = inverse(sc.world(root)?)?;
    let mut b: Option<([f32; 3], [f32; 3])> = None;
    for o in children_recursive(sc, root) {
        if !shown(sc, o) {
            continue;
        }
        let m = inv * sc.world(o)?;
        for c in sc.bounds(o)? {
            let p = (m * Vector3::from(c)).0;
            let (lo, hi) = b.get_or_insert((p, p));
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
    }
    Ok(b.map_or((DVec3::ZERO, DVec3::ZERO), |(lo, hi)| (Vector3::from(lo).into(), Vector3::from(hi).into())))
}

/// Height layers of the visible geometry under `root`, in its frame: the plan box of the surfaces in each slice, exact. An
/// object with modifiers adds the corners of its evaluated bounds, so generated geometry is covered too.
pub fn local_layers(sc: &mut Scene, root: ObjectId) -> Result<Vec<Layer>> {
    sc.update()?;
    let inv = DMat4::from(inverse(sc.world(root)?)?);
    let (mut tris, mut pts) = (Vec::new(), Vec::new());
    for o in children_recursive(sc, root) {
        if !shown(sc, o) {
            continue;
        }
        let m = inv * DMat4::from(sc.world(o)?);
        let g = if sc[o].kind == "MESH" { Some(sc.geometry(o)?) } else { None };
        let faced = g.filter(|g| g.faces() > 0);
        let whole = faced.is_some();
        if let Some(g) = faced {
            let v: Vec<DVec3> = many::map(&g.positions, |p| m.transform_point3(DVec3::from_array(p.map(f64::from))));
            tris.extend(g.triangle_verts().map(|t| t.map(|i| v[i as usize])));
        }
        if !sc[o].modifiers.is_empty() || !whole {
            pts.extend(sc.bounds(o)?.map(|c| m.transform_point3(DVec3::from_array(c.map(f64::from)))));
        }
    }
    let round = |v: DVec2| DVec2::new(py_round(v.x, 5), py_round(v.y, 5));
    let mut out = pl::layers_of_triangles(&tris, &pts, &Cut::default());
    for l in &mut out {
        *l = Layer { z0: py_round(l.z0, 5), z1: py_round(l.z1, 5), lo: round(l.lo), hi: round(l.hi) };
    }
    Ok(out)
}

fn numbers<const N: usize>(v: &Value) -> Result<[f64; N]> {
    let l: Option<Vec<f64>> = v.as_array().and_then(|l| l.iter().map(Value::as_f64).collect());
    l.and_then(|l| l.try_into().ok()).ok_or_else(|| anyhow!("{}: expected {N} numbers", v.repr()))
}

/// A prop's bounds: its card's, else measured.
fn bounds_of(sc: &mut Scene, p: &Prop) -> Result<(DVec3, DVec3)> {
    match p.card.get("bounds") {
        Some(b) if !b.is_null() => Ok((numbers(&b["min"])?.into(), numbers(&b["max"])?.into())),
        _ => local_bounds(sc, p.root),
    }
}

fn layers_of(p: &Prop) -> Result<Vec<Layer>> {
    let l = p.card.get("layers").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let layer = |v| numbers(v).map(|[z0, z1, x0, y0, x1, y1]| Layer { z0, z1, lo: DVec2::new(x0, y0), hi: DVec2::new(x1, y1) });
    l.iter().map(layer).collect()
}

fn flag(card: &Table, key: &str) -> bool {
    card.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn footprint_of(sc: &mut Scene, p: &Prop) -> Result<Footprint> {
    let (lo, hi) = bounds_of(sc, p)?;
    Ok(Footprint {
        name: p.name.clone(),
        lo,
        hi,
        front: Front::read(p.card.get("front").and_then(Value::as_str).unwrap_or("-Y"))?,
        flat: flag(&p.card, "flat"),
        wall_origin: p.card.get("origin").and_then(Value::as_str).is_some_and(|o| o.starts_with("wall")),
        layers: layers_of(p)?,
    })
}

/// Everything that is placed already and blocks (a card's `blocks = false` opts out), layer by layer, and the sets'
/// obstacles.
fn others(ctx: &mut Ctx) -> Result<Vec<Prism>> {
    ctx.sc.update()?;
    let mut out = Vec::new();
    for p in ctx.props.values() {
        if p.card.get("blocks").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        let (lo, hi) = bounds_of(&mut ctx.sc, p)?;
        let world = ctx.sc.world(p.root)?.into();
        out.extend(pl::prisms_of(&p.name, lo, hi, &world, flag(&p.card, "flat"), &layers_of(p)?));
    }
    for st in ctx.sets.values() {
        for ob in obstacles(&st.card) {
            let name = format!("{}:{}", st.name, ob["name"].as_str().unwrap_or(""));
            let world = ctx.sc.world(st.root)?.into();
            out.push(pl::prism_of(&name, numbers(&ob["min"])?.into(), numbers(&ob["max"])?.into(), &world, false));
        }
    }
    Ok(out)
}

fn obstacles(card: &Table) -> &[Value] {
    card.get("obstacles").and_then(Value::as_array).map_or(&[], Vec::as_slice)
}

/// The surface `on` names, `"<prop or set>[:<use name>]"`: a `use.rest` plane or edge, or a `use.surface` panel.
fn surface(ctx: &mut Ctx, on: Option<&Value>, who: &str) -> Result<Surface> {
    let given = on.unwrap_or(&Value::Null);
    let Some(on) = given.as_str().filter(|s| !s.is_empty()) else {
        bail!("{who}: place.on must be \"<prop or set>:<surface>\", got {}", given.repr());
    };
    let (owner, name) = on.split_once(':').unwrap_or((on, ""));
    let prop = ctx.props.get(owner);
    let Some((root, card)) = prop.map(|p| (p.root, &p.card)).or_else(|| ctx.sets.get(owner).map(|s| (s.root, &s.card))) else {
        bail!(
            "{who}: on = {}: no prop or set {} (props are placed in order; have {}, sets {})",
            on.repr(),
            owner.repr(),
            ctx.props.sorted(),
            ctx.sets.sorted()
        );
    };
    let uses = |kind: &str| card.get("use").and_then(|u| u.get(kind)).and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
    let entries = || uses("rest").iter().chain(uses("surface"));
    let names = || entries().filter_map(|e| e["name"].as_str()).collect::<Vec<_>>().repr();
    let entry = if name.is_empty() {
        let mut planes = uses("rest").iter().filter(|e| e.get("type").is_none_or(|t| t == "plane"));
        match (planes.next(), planes.next()) {
            (Some(one), None) => one,
            _ => bail!("{who}: on = {}: name a surface of {} ({})", on.repr(), owner.repr(), names()),
        }
    } else {
        entries().find(|e| e["name"] == name).ok_or_else(|| {
            anyhow!("{who}: on = {}: {} has no rest plane, edge or surface {} ({})", on.repr(), owner.repr(), name.repr(), names())
        })?
    };
    let bounds = prop.map(|p| bounds_of(&mut ctx.sc, p)).transpose()?;
    let world = ctx.sc.world(root)?.into();
    let label = format!("{owner}:{}", entry["name"].as_str().unwrap_or(""));
    let none = Table::new();
    pl::surface_from_entry(&label, entry.as_object().unwrap_or(&none), &world, bounds).map_err(|e| anyhow!("{who}: on = {}: {e}", on.repr()))
}

/// The prop that owns a surface: its footprint never blocks what stands on it, even where its bounds rise above the
/// surface (a headboard, a shelf). A set's obstacles still block.
fn host_of(ctx: &Ctx, on: Option<&Value>) -> String {
    let owner = on.and_then(Value::as_str).unwrap_or("").split(':').next().unwrap_or("");
    if ctx.props.contains(owner) { owner.to_owned() } else { String::new() }
}

/// What a `facing` or a `near:` points at.
struct Aim {
    at: pl::Target,
    plan: DVec2,
    yaw: f64,
    name: String,
}

impl Aim {
    fn point(plan: DVec2) -> Aim {
        Aim { at: pl::Target::Point(plan), plan, yaw: 0.0, name: String::new() }
    }
}

fn plan(p: Vector3) -> DVec2 {
    DVec3::from(p).truncate()
}

/// A prop's name, a `prop:use` point, a set or a `set:use` point, `[x, y]` or `[x, y, z]` in the world.
fn aim(ctx: &mut Ctx, v: &Value, who: &str) -> Result<Aim> {
    if let Some(l) = v.as_array().filter(|l| matches!(l.len(), 2 | 3) && l.iter().all(Value::is_number)) {
        let n = |i: usize| l[i].as_f64().unwrap_or(0.0);
        return Ok(Aim::point(DVec2::new(n(0), n(1))));
    }
    if let Some(s) = v.as_str() {
        let (owner, name) = s.split_once(':').unwrap_or((s, ""));
        if name.is_empty()
            && let Some(p) = ctx.props.get(owner)
        {
            let (lo, hi) = bounds_of(&mut ctx.sc, p)?;
            let r = pl::prism_of(owner, lo, hi, &ctx.sc.world(p.root)?.into(), flag(&p.card, "flat")).rect;
            return Ok(Aim { at: pl::Target::Rect(r), plan: r.centre, yaw: r.yaw, name: owner.to_owned() });
        }
        if let Some(st) = ctx.sets.get(owner) {
            if name.is_empty() {
                return Ok(Aim::point(plan(ctx.sc.world(st.root)?.translation())));
            }
            let entry = ["look", "rest", "surface"]
                .iter()
                .filter_map(|k| st.card.get("use")?.get(k)?.as_array())
                .flatten()
                .find(|e| e["name"] == name)
                .ok_or_else(|| anyhow!("{who}: {}: set {} has no use point {}", s.repr(), owner.repr(), name.repr()))?;
            let at = ["point", "center", "a"].iter().find_map(|k| entry.get(k).filter(|p| !p.is_null())).unwrap_or(&Value::Null);
            return Ok(Aim::point(plan(st.world(&mut ctx.sc, crate::prop::vec3(at)?)?)));
        }
        if name.is_empty() {
            bail!("{who}: {} is neither a prop nor a set (props placed so far: {})", s.repr(), ctx.props.sorted());
        }
    }
    let p = targets::point(ctx, v).map_err(|e| anyhow!("{who}: cannot point at {} while the props are built: {e}", v.repr()))?;
    Ok(Aim::point(plan(p)))
}

/// One name or a list of them.
fn strings(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(l)) => l.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
        _ => Vec::new(),
    }
}

fn avoided(ctx: &Ctx, spec: &Table, who: &str) -> Result<Vec<String>> {
    let avoid = strings(spec.get("avoid"));
    let mut known: Vec<String> = ctx.props.names().map(str::to_owned).collect();
    for st in ctx.sets.values() {
        known.extend(obstacles(&st.card).iter().map(|o| format!("{}:{}", st.name, o["name"].as_str().unwrap_or(""))));
    }
    if let Some(a) = avoid.iter().find(|a| !known.contains(a)) {
        bail!("{who}: avoid {}: no such prop (placed so far: {})", a.repr(), sorted(&known));
    }
    Ok(avoid)
}

fn number(spec: &Table, key: &str, default: f64, who: &str) -> Result<f64> {
    spec.get(key).map_or(Ok(default), |v| v.as_f64().ok_or_else(|| anyhow!("{who}: {key} = {}: expected a number", v.repr())))
}

fn unknown(spec: &Table, keys: &[&str], who: &str, what: &str) -> Result<()> {
    let mut bad: Vec<&str> = spec.keys().map(String::as_str).filter(|k| !keys.contains(k)).collect();
    if bad.is_empty() {
        return Ok(());
    }
    bad.sort_unstable();
    bail!("{who}: unknown {what} key(s) {} (valid: {})", bad.repr(), sorted(keys))
}

fn rule(ctx: &mut Ctx, spec: &Table, who: &str, default_yaw: f64) -> Result<(Surface, Rule)> {
    unknown(spec, &PLACE_KEYS, who, "place")?;
    let Some(on) = spec.get("on") else { bail!("{who}: place needs `on` = \"<prop or set>:<surface>\"") };
    let surface = surface(ctx, Some(on), who)?;
    let clear = number(spec, "clear", CLEAR, who)?;
    if clear < 0.0 {
        bail!("{who}: clear must be >= 0");
    }
    let avoid = avoided(ctx, spec, who)?;
    let facing = match spec.get("facing") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => n.as_f64().map(Facing::Yaw),
        Some(v) => Some(Facing::Point(aim(ctx, v, who)?.plan)),
    };
    let align = strings(spec.get("align")).into_iter().map(|a| a.strip_prefix("edge:").map_or(a.clone(), str::to_owned)).collect();
    let center = Value::from("center");
    let written = spec.get("at").unwrap_or(&center);
    let wrong = || {
        anyhow!("{who}: at must be [u, v], \"center\", \"near:<target>\" or [[u0, v0], [u1, v1]], got {}", written.repr())
    };
    let at = match written {
        Value::String(s) if s == "center" => Spot::Center,
        Value::String(s) => {
            let what = s.strip_prefix("near:").ok_or_else(wrong)?;
            let t = aim(ctx, &Value::from(what), who)?;
            Spot::Near(Near {
                target: t.at,
                distance: number(spec, "distance", clear, who)?,
                bearing: number(spec, "bearing", 0.0, who)?,
                target_name: t.name,
                target_yaw: t.yaw,
            })
        }
        Value::Array(l) if l.len() == 2 && l.iter().all(Value::is_array) => {
            Spot::Region(numbers(&l[0]).map_err(|_| wrong())?.into(), numbers(&l[1]).map_err(|_| wrong())?.into())
        }
        Value::Array(l) if matches!(l.len(), 1 | 2) => {
            let n = |i: usize| l.get(i).map_or(Some(0.0), Value::as_f64).ok_or_else(wrong);
            Spot::At(DVec2::new(n(0)?, n(1)?))
        }
        Value::Number(n) => Spot::At(DVec2::new(n.as_f64().ok_or_else(wrong)?, 0.0)),
        _ => return Err(wrong()),
    };
    if spec.contains_key("distance") && !matches!(at, Spot::Near(_)) {
        bail!("{who}: distance belongs to at = \"near:<target>\"");
    }
    // without a facing a prop stands turned by its own `yaw`
    let facing = facing.or((default_yaw != 0.0).then_some(Facing::Yaw(default_yaw)));
    let seed = number(spec, "seed", 0.0, who)? as i64;
    Ok((surface, Rule { at, facing, align, clear, avoid, host: host_of(ctx, Some(on)), seed, ..Rule::default() }))
}

/// Where a built prop goes by its `place` table; `who` names it in an error, `default_yaw` is its `yaw` (degrees).
pub fn solve(ctx: &mut Ctx, prop: &Prop, spec: &Table, who: &str, default_yaw: f64) -> Result<Placement> {
    let (surface, rule) = rule(ctx, spec, who, default_yaw)?;
    let (fp, others) = (footprint_of(&mut ctx.sc, prop)?, others(ctx)?);
    pl::place(&surface, &fp, &others, &rule, Some(&prop.name)).map_err(|e| {
        let e = e.to_string();
        anyhow!("{who}: {}", e.strip_prefix(&format!("{}: ", prop.name)).unwrap_or(&e))
    })
}

/// Where the built props of a `[[scatter]]` go, in order.
pub fn solve_scatter(ctx: &mut Ctx, props: &[Prop], spec: &Table, who: &str) -> Result<Vec<Placement>> {
    unknown(spec, &SCATTER_KEYS, who, "scatter")?;
    let surface = surface(ctx, spec.get("on"), who)?;
    let avoid = avoided(ctx, spec, who)?;
    let region = match spec.get("region").filter(|r| !r.is_null()) {
        None => None,
        Some(r) => {
            let corner = |i: usize| r.get(i).and_then(|p| numbers::<2>(p).ok()).map(DVec2::from);
            let two = corner(0).zip(corner(1)).filter(|_| r.as_array().is_some_and(|r| r.len() == 2));
            Some(two.ok_or_else(|| anyhow!("{who}: region must be [[u0, v0], [u1, v1]], got {}", r.repr()))?)
        }
    };
    let yaw = match spec.get("yaw") {
        None => (0.0, 0.0),
        Some(v) if v.is_number() => (v.as_f64().unwrap_or(0.0), v.as_f64().unwrap_or(0.0)),
        Some(v) => numbers::<2>(v).map(|[a, b]| (a, b)).map_err(|e| anyhow!("{who}: yaw = {e}"))?,
    };
    let fps = props.iter().map(|p| footprint_of(&mut ctx.sc, p)).collect::<Result<Vec<_>>>()?;
    let others = others(ctx)?;
    let host = host_of(ctx, spec.get("on"));
    let how = Scatter {
        region,
        min_dist: number(spec, "min_dist", 0.0, who)?,
        yaw,
        clear: number(spec, "clear", CLEAR, who)?,
        avoid,
        seed: number(spec, "seed", 0.0, who)? as i64,
        host: &host,
        ..Scatter::default()
    };
    pl::scatter(&surface, &fps, &others, &how).map_err(|e| {
        let e = e.to_string();
        anyhow!("{who}: {}", e.strip_prefix("scatter: ").unwrap_or(&e))
    })
}

/// Put a root where a placement says (its world matrix, parent or not).
pub fn apply(sc: &mut Scene, root: ObjectId, p: &Placement) -> Result<()> {
    sc.place(root, &(Matrix4::from_translation(p.pose.origin.into()) * Matrix4::rotation_axis(p.pose.yaw, Axis::Z)), None)
}

/// A placement's line in the build's log.
pub fn log(ctx: &mut Ctx, p: &Placement) {
    let near = p.clearance.prop.as_ref().map_or(String::new(), |(name, m)| format!(", nearest {name} {:.0} mm", m * 1000.0));
    let o = p.pose.origin;
    ctx.log(format_args!(
        "place {} on {}: ({:.3}, {:.3}, {:.3}) yaw {:.1} deg, {:.0} mm from the edge{near}",
        p.name,
        p.surface,
        o.x,
        o.y,
        o.z,
        p.pose.yaw.to_degrees(),
        p.clearance.edge * 1000.0
    ));
}
