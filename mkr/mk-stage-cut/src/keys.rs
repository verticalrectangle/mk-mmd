//! keys: declarative keys on set, prop and object properties (docs/design.md: Keys): storm flashes, fog, light levels,
//! visibility; on a lane's hits; then what a prop's card makes of its keyed properties (`rates`, `deals`), what a
//! `[[glitch]]` breaks up for good, and when a member shows (`[[cast]] shows`). Grade A for the choice of keys, B for
//! their values.

use crate::looks::{interp, object_records};
use anyhow::{Result, anyhow, bail, ensure};
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_build::lanes;
use mk_ctx::{Ctx, Report, Table};
use mk_film::cut::frame_of;
use mk_film::cut::look::select;
use mk_scene::{Bag, Data, Interp, KeyOptions, KeyWrite, Object, ObjectId, Owner, Scene, Val};
use serde_json::{Map, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use toml::Value as Toml;

fn number(v: &Toml) -> Option<f64> {
    v.as_float().or_else(|| v.as_integer().map(|n| n as f64))
}

/// A key's value: a number, or a flag as 0 or 1.
fn level(v: &Toml) -> Option<f64> {
    number(v).or_else(|| v.as_bool().map(|b| f64::from(u8::from(b))))
}

/// A list of `[t, v]`.
fn pairs(v: &Toml, value: fn(&Toml) -> Option<f64>) -> Option<Vec<[f64; 2]>> {
    let pair = |k: &Toml| match k.as_array()?.as_slice() {
        [t, v] => Some([number(t)?, value(v)?]),
        _ => None,
    };
    v.as_array()?.iter().map(pair).collect()
}

fn in_order(mut keys: Vec<[f64; 2]>) -> Vec<[f64; 2]> {
    keys.sort_by(|a, b| np::order(a[0], b[0]).then(np::order(a[1], b[1])));
    keys
}

/// The property a `[[key]]` writes.
struct Place {
    owner: Data,
    path: String,
    index: i32,
}

/// The property's value at each frame: its curve's when it is animated, else as it stands.
fn base_values(sc: &mut Scene, owner: Data, path: &str, index: i32, frames: &[f64]) -> Result<Vec<f64>> {
    let keyed = sc.fcurve(owner, path, index).is_some_and(|c| !sc.key_slices(c).is_empty());
    if keyed && let Some(v) = sc.curve(owner, path, index, frames)? {
        return Ok(v);
    }
    Ok(vec![sc.value(owner, path, index)?; frames.len()])
}

/// The keys of a `[[key]]` that fires on a lane, and how they go from one to the next unless it says.
fn lane_keys(ctx: &mut Ctx, spec: &toml::Table, at: &str, place: &Place) -> Result<(Vec<[f64; 2]>, Interp)> {
    if spec.contains_key("keys") {
        bail!("{at}: give `keys` or `lane`, not both");
    }
    let hits = ctx.data.get("audio").and_then(|a| a.get("hits")).and_then(Value::as_str).filter(|h| !h.is_empty());
    let hits = hits.ok_or_else(|| anyhow!("{at}: `lane` reads the [audio] hits file (write it with `mk timeline hits`)"))?;
    let choice = lanes::choice(&mk_base::table::Table::new(spec, at), at).map_err(|e| anyhow!("{at}: {e}"))?;
    let times = lanes::load(&ctx.path(hits)).and_then(|h| lanes::pick(&h, &choice)).map_err(|e| anyhow!("{at}: {e}"))?;
    if times.is_empty() {
        bail!("{at}: lane {} has no hit there (from, to, min_db)", choice.lane.repr());
    }
    let pulse = match spec.get("pulse") {
        None => None,
        Some(p) => Some(pairs(p, number).filter(|p| !p.is_empty()).ok_or_else(|| {
            anyhow!("{at}: pulse = [[dt, value], ...] (seconds after each hit)")
        })?),
    };
    let (values, step) = (spec.get("values"), spec.get("step"));
    if values.is_some() && (pulse.is_some() || step.is_some()) {
        bail!(
            "{at}: give `values` or `{}`, not both (`values`: on each hit the property takes the next value of the list)",
            if pulse.is_some() { "pulse" } else { "step" }
        );
    }
    if let Some(step) = step {
        let count = |k: &str, v: &Toml| {
            number(v).ok_or_else(|| anyhow!("{at}: {k} = {}: a number (a counting key: `start`, then `step` more per hit)", v.repr()))
        };
        let step = count("step", step)?;
        let start = match spec.get("start") {
            Some(v) => count("start", v)?,
            None => base_values(&mut ctx.sc, place.owner, &place.path, place.index, &[ctx.frame0 as f64])?[0],
        };
        if pulse.as_ref().is_some_and(|p| p.iter().any(|k| k[0] < 0.0)) {
            bail!("{at}: a counting key's pulse = [[dt, share], ...] with dt >= 0 (seconds after the hit)");
        }
        let how = if pulse.is_some() { Interp::Linear } else { Interp::Constant };
        return Ok((lanes::steps(&times, start, step, pulse.map(in_order).as_deref()), how));
    }
    if spec.contains_key("start") {
        bail!("{at}: `start` goes with `step` (a counting key)");
    }
    if let Some(v) = values {
        let list: Option<Vec<f64>> = v.as_array().and_then(|l| l.iter().map(|x| number(x).filter(|x| x.is_finite())).collect());
        let list = list.filter(|l| !l.is_empty()).ok_or_else(|| {
            anyhow!("{at}: values = [v0, v1, ...]: a list of numbers, the value the property takes on each hit in turn (got {})", v.repr())
        })?;
        return Ok((times.iter().zip(list.iter().cycle()).map(|(t, v)| [*t, *v]).collect(), Interp::Constant));
    }
    let Some(pulse) = pulse else { return Ok((times.iter().map(|t| [*t, *t]).collect(), Interp::Constant)) };
    let mut out = Vec::with_capacity(times.len() * pulse.len());
    for (i, t) in times.iter().enumerate() {
        let next = times.get(i + 1);
        out.extend(pulse.iter().filter(|p| next.is_none_or(|n| t + p[0] < n - 1e-6)).map(|p| [t + p[0], p[1]]));
    }
    Ok((out, Interp::Linear))
}

fn target(ctx: &Ctx, name: &str) -> Result<ObjectId> {
    let of = ctx.sets.get(name).map(|s| s.root).or_else(|| ctx.props.get(name).map(|p| p.root));
    of.or_else(|| ctx.sc.find(name)).ok_or_else(|| anyhow!("key target {}: no set, prop or object of that name", name.repr()))
}

/// The datablock and path of an object's property `prop`: one of its own, its data's (`data.`), or its own by path.
fn property(ctx: &Ctx, ob: ObjectId, prop: &str) -> (Data, String) {
    if ctx.sc[ob].custom.0.contains_key(prop) {
        (ob.into(), format!("[\"{prop}\"]"))
    } else if let (Some(inner), Some(data)) = (prop.strip_prefix("data."), ctx.sc.data(ob)) {
        (data, inner.to_owned())
    } else {
        (ob.into(), prop.to_owned())
    }
}

/// One `[[key]]`: what it is called in the report, and how many keys it wrote.
fn key(ctx: &mut Ctx, spec: &toml::Table) -> Result<(String, usize, Place)> {
    let text = |k: &str| spec.get(k).and_then(Toml::as_str).ok_or_else(|| anyhow!("[[key]] {k} = {}: expected a name", spec.get(k).repr()));
    let (on, prop) = (text("target")?, text("prop")?);
    let at = format!("[[key]] {on}.{prop}");
    let ob = target(ctx, on)?;
    let index = match spec.get("index") {
        None => 0,
        Some(i) => number(i).ok_or_else(|| anyhow!("{at}: index = {}: a whole number", i.repr()))? as i32,
    };
    let (owner, path) = property(ctx, ob, prop);
    let place = Place { owner, path, index };
    let (keys, how) = if spec.contains_key("lane") {
        lane_keys(ctx, spec, &at, &place)?
    } else if spec.contains_key("step") || spec.contains_key("start") {
        bail!("{at}: `step` and `start` count the hits of a `lane`");
    } else if spec.contains_key("values") {
        bail!("{at}: `values` steps through a list on the hits of a `lane` (or put the values in `keys`)");
    } else {
        let keys = spec.get("keys").map_or(Some(Vec::new()), |k| pairs(k, level));
        (in_order(keys.ok_or_else(|| anyhow!("{at}: keys = [[t, v], ...] (clip seconds and values)"))?), Interp::Bezier)
    };
    if keys.is_empty() {
        bail!("{at}: no keys");
    }
    let how = match spec.get("interp") {
        None => how,
        Some(i) => i.as_str().and_then(interp).ok_or_else(|| anyhow!("{at}: interp = {}: BEZIER, LINEAR or CONSTANT", i.repr()))?,
    };
    let frames: Vec<f64> = keys.iter().map(|k| ctx.frame(k[0])).collect();
    let mut values: Vec<f64> = keys.iter().map(|k| k[1]).collect();
    let relative = spec.get("relative").is_some_and(mk_base::table::truthy);
    let sc = &mut ctx.sc;
    if relative {
        let was = base_values(sc, owner, &place.path, index, &frames).map_err(|e| anyhow!("{at}: {e}"))?;
        values.iter_mut().zip(was).for_each(|(v, w)| *v = w + *v);
    } else {
        sc.value(owner, &place.path, index).map_err(|e| anyhow!("{at}: {e}"))?; // a property that is not there is a typo
    }
    let options = KeyOptions { interp: how, replace: !relative, group: None, linear_ends: None };
    sc.key(owner, &place.path, index, &frames, &values, options).map_err(|e| anyhow!("{at}: {e}"))?;
    Ok((format!("{on}.{prop}"), keys.len(), place))
}

/// The entries of these properties (target, `prop`) keyed again on the built scene as the project has them now: the first
/// of each puts its keys in the place of all that were there. What was keyed: owner and path. `was`: the entries of the
/// build that made the scene; an error where its keys are no longer what those say, as a later stage wrote them too.
pub fn again(ctx: &mut Ctx, places: &BTreeSet<(String, String)>, was: &[toml::Table]) -> Result<(Report, Vec<(Owner, String)>)> {
    let project = ctx.project.clone();
    let named = |spec: &toml::Table, k: &str| spec.get(k).and_then(Toml::as_str).unwrap_or_default().to_owned();
    let mine = |s: &toml::Table| places.contains(&(named(s, "target"), named(s, "prop")));
    let stood: HashMap<_, _> = curves(ctx, places)?;
    for spec in was.iter().filter(|s| mine(s)) {
        key(ctx, spec)?;
    }
    if let Some(((on, prop), _)) = curves(ctx, places)?.into_iter().find(|(k, c)| stood.get(k) != Some(c)) {
        bail!("a stage after the keys wrote {on}'s {prop} too");
    }
    let (mut out, mut keyed) = (Report::new(), Vec::new());
    for spec in project.entries("key").filter(|s| mine(s)) {
        let (name, n, place) = key(ctx, spec)?;
        out.insert(name, n.into());
        keyed.push((ctx.sc.owner(place.owner), place.path));
    }
    Ok((out, keyed))
}

/// The keys these properties have: frames, values and ways between them, of each of their curves.
fn curves(ctx: &mut Ctx, places: &BTreeSet<(String, String)>) -> Result<HashMap<(String, String), Vec<Curve>>> {
    let mut out = HashMap::new();
    for (on, prop) in places {
        let ob = target(ctx, on)?;
        let (owner, path) = property(ctx, ob, prop);
        let of = |sc: &mut Scene, i| sc.fcurve(owner, &path, i).map(|c| {
            let k = sc.key_slices(c);
            (k.frame.to_vec(), k.value.to_vec(), k.interp.to_vec())
        });
        out.insert((on.clone(), prop.clone()), (0..4).filter_map(|i| of(&mut ctx.sc, i)).collect());
    }
    Ok(out)
}

type Curve = (Vec<f32>, Vec<f32>, Vec<u8>);

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let project = ctx.project.clone();
    let mut out = Report::new();
    for spec in project.entries("key") {
        let (name, n, _) = key(ctx, spec)?;
        out.insert(name, n.into());
    }
    rates(ctx, &mut out)?;
    deals(ctx, &mut out)?;
    if !out.is_empty() {
        ctx.log(format_args!("keys {}", out.len()));
    }
    let hidden = glitched(ctx)?;
    if !hidden.is_empty() {
        out.insert("_glitch_hidden".into(), hidden.into());
    }
    let shown = cast_shown(ctx)?;
    if !shown.is_empty() {
        out.insert("_cast_hidden".into(), shown.into());
    }
    Ok(out)
}

/// The entries of a prop's card under `key`, with the prop's root.
fn cards(ctx: &Ctx, key: &str) -> Vec<(String, ObjectId, Value)> {
    let of = |(name, p): (&str, &mk_ctx::Prop)| -> Vec<(String, ObjectId, Value)> {
        let list = p.card.get(key).and_then(Value::as_array);
        list.into_iter().flatten().map(|r| (name.to_owned(), p.root, r.clone())).collect()
    };
    ctx.props.iter().flat_map(of).collect()
}

fn named<'v>(card: &'v Value, key: &str, prop: &str) -> Result<&'v str> {
    card[key].as_str().ok_or_else(|| anyhow!("prop {}: its card's `{key}` names no property", prop.repr()))
}

/// A card's `rates` = `[{rate, into, per}]`: the property `into` keyed on every frame with the running integral of the
/// keyed `rate` / `per` over clip seconds, 0 at clip second 0 (Simpson's rule, linear past the build's frames): a speed
/// change never jumps what turns.
fn rates(ctx: &mut Ctx, out: &mut Report) -> Result<()> {
    let frames = ctx.frames();
    let half: Vec<f64> = frames.iter().take(frames.len().saturating_sub(1)).map(|f| f + 0.5).collect();
    for (name, root, r) in cards(ctx, "rates") {
        let (path, into) = (format!("[\"{}\"]", named(&r, "rate", &name)?), named(&r, "into", &name)?);
        let sc = &mut ctx.sc;
        let keyed = sc.fcurve(root, &path, 0).filter(|c| !sc.key_slices(*c).is_empty());
        let (Some(c), false) = (keyed, frames.len() < 2) else { continue };
        let (v, mid) = (sc.curve_values(c, &frames)?, sc.curve_values(c, &half)?);
        let over = 6.0 * ctx.fps * r["per"].as_f64().unwrap_or(1.0);
        let mut total = Vec::with_capacity(frames.len());
        total.push(0.0);
        let mut sum = 0.0;
        for (w, m) in v.windows(2).zip(&mid) {
            sum += (w[0] + 4.0 * m + w[1]) / over;
            total.push(sum);
        }
        let zero = np::interp1(ctx.frame0 as f64, &frames, &total);
        total.iter_mut().for_each(|t| *t -= zero);
        let options = KeyOptions { interp: Interp::Linear, linear_ends: Some(true), ..KeyOptions::default() };
        sc.key(root, &format!("[\"{into}\"]"), 0, &frames, &total, options)?;
        out.insert(format!("{name}.{into}"), frames.len().into());
    }
    Ok(())
}

/// A card's `deals` = `[{from, into}]`: the keys of `from` dealt out in time order, in turn, into the properties `into`,
/// CONSTANT, so that each volley falls its whole life while the next one goes off.
fn deals(ctx: &mut Ctx, out: &mut Report) -> Result<()> {
    for (name, root, d) in cards(ctx, "deals") {
        let from = format!("[\"{}\"]", named(&d, "from", &name)?);
        let Some(keys) = ctx.sc.keys(root, &from, 0).filter(|k| !k.is_empty()) else { continue };
        let order = np::argsort(&keys.frame);
        let into: Vec<&str> = d["into"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        for (i, prop) in into.iter().enumerate().take(order.len()) {
            let mine = || order.iter().skip(i).step_by(into.len());
            let frames: Vec<f64> = mine().map(|k| keys.frame[*k]).collect();
            let values: Vec<f64> = mine().map(|k| keys.value[*k]).collect();
            ctx.sc.key(root, &format!("[\"{prop}\"]"), 0, &frames, &values, KeyOptions::interp(Interp::Constant))?;
            out.insert(format!("{name}.{prop}"), frames.len().into());
        }
    }
    Ok(())
}

/// By glitch, how many objects it names: each hidden from the frame its window ends on, so they stay gone.
fn glitched(ctx: &mut Ctx) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    let specs: Vec<Table> = match ctx.data.get("glitch") {
        Some(Value::Object(t)) => vec![t.clone()],
        _ => ctx.entries("glitch").cloned().collect(),
    };
    if specs.is_empty() {
        return Ok(out);
    }
    let records = object_records(&ctx.sc);
    for (i, g) in specs.iter().enumerate() {
        let patterns: Vec<String> = match g.get("objects") {
            Some(Value::String(s)) => vec![s.clone()],
            Some(Value::Array(l)) => l.iter().filter_map(Value::as_str).map(str::to_owned).collect(),
            other => bail!("glitch {i}: objects = {}: expected object patterns", other.repr()),
        };
        let hit = select(records.iter().map(|r| r.obj()), &patterns);
        if hit.is_empty() {
            ctx.warn(format_args!("glitch {i}: no object matches {}, so nothing is hidden after it", patterns.repr()));
            continue;
        }
        let to = g.get("to").and_then(Value::as_f64).ok_or_else(|| anyhow!("glitch {i}: `to` is clip seconds"))?;
        let end = frame_of(to, ctx.fps, ctx.frame0) as f64;
        let sc = &mut ctx.sc;
        let frames = [end - 1.0, end];
        // as each was on the window's last frame
        let values = hit
            .iter()
            .map(|&h| Ok([base_values(sc, records[h].id.into(), "hide_render", 0, &frames[..1])?[0], 1.0]))
            .collect::<Result<Vec<_>>>()?;
        let options = KeyOptions { interp: Interp::Constant, replace: false, ..KeyOptions::default() };
        let writes: Vec<KeyWrite> = hit
            .iter()
            .zip(&values)
            .map(|(&h, values)| KeyWrite {
                owner: records[h].id.into(),
                path: "hide_render",
                index: 0,
                frames: &frames,
                values,
                options: options.clone(),
            })
            .collect();
        sc.key_many(&writes)?;
        out.insert(i.to_string(), hit.len().into());
    }
    Ok(out)
}

/// What a hidden object is drawn as: geometry (an empty only when it instances something).
const DRAWN: [&str; 10] = ["MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL", "GREASEPENCIL"];

/// By object, those that ride on it directly: under it (its bones too), deformed or carried by it (a modifier whose object
/// or target it is), held by a Child Of or Armature constraint on it.
fn carried(sc: &Scene) -> HashMap<String, Vec<ObjectId>> {
    fn ids(v: &Val, out: &mut Vec<String>) {
        match v {
            Val::Id(r) => out.push(r.name.clone()),
            Val::List(l) => l.iter().for_each(|v| ids(v, out)),
            Val::Map(m) => m.iter().for_each(|(_, v)| ids(v, out)),
            _ => {}
        }
    }
    fn named(b: &Bag, k: &str, out: &mut Vec<String>) {
        if let Some(v) = b.get(k) {
            ids(v, out);
        }
    }
    let mut out: HashMap<String, Vec<ObjectId>> = HashMap::new();
    let mut on = Vec::new();
    for id in sc.scene_objects() {
        let o = &sc[id];
        on.extend(o.parent.clone());
        for m in &o.modifiers {
            named(&m.props.0, "object", &mut on);
            named(&m.props.0, "target", &mut on);
        }
        for c in o.constraints.iter().filter(|c| matches!(c.kind.as_str(), "CHILD_OF" | "ARMATURE")) {
            on.extend(c.target.clone());
            named(&c.props.0, "targets", &mut on);
        }
        on.drain(..).for_each(|t| out.entry(t).or_default().push(id));
    }
    out
}

/// By member with `shows`, how many objects were keyed: she and what rides on her are hidden from render on the frames
/// outside her spans; an object hidden before on a frame stays so. Her motion and her simulations run as before.
fn cast_shown(ctx: &mut Ctx) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    let frames = ctx.frames();
    let mut rides = None;
    for spec in ctx.project.clone().entries("cast") {
        let Some(shows) = spec.get("shows") else { continue };
        let name = spec.get("name").and_then(Toml::as_str).unwrap_or_default();
        let spans = pairs(shows, number).filter(|s| !s.is_empty() && s.iter().all(|s| s[0] < s[1]));
        let spans = spans.ok_or_else(|| anyhow!("cast {}: shows = {}: a list of [from, to] clip seconds, e.g. shows = [[0.0, 9.5]]", name.repr(), shows.repr()))?;
        let m = ctx.cast.get(name).filter(|m| ctx.sc.has(m.root) && ctx.sc.has(m.arm));
        let (root, arm) = m.map(|m| (m.root, m.arm)).ok_or_else(|| {
            anyhow!("cast {}: shows: she is not in the scene (the cast stage makes her)", name.repr())
        })?;
        let on = spans.iter().map(|s| s.map(|t| frame_of(t, ctx.fps, ctx.frame0) as f64)).collect::<Vec<_>>();
        let outside: Vec<bool> = frames.iter().map(|f| !on.iter().any(|s| s[0] <= *f && *f < s[1])).collect();
        let rides = rides.get_or_insert_with(|| carried(&ctx.sc));
        let mut hers = HashSet::from([root, arm]);
        let mut todo = vec![root, arm];
        while let Some(o) = todo.pop() {
            for r in rides.get(ctx.sc.name(o)).into_iter().flatten() {
                if hers.insert(*r) {
                    todo.push(*r);
                }
            }
        }
        let mut hers: Vec<ObjectId> = hers.into_iter().collect();
        hers.retain(|&o| {
            let o: &Object = &ctx.sc[o];
            let instances = || o.props.0.get("instance_type").and_then(Val::as_str).is_some_and(|t| t != "NONE");
            DRAWN.contains(&o.kind.as_str()) || (o.kind == "EMPTY" && instances())
        });
        hers.sort_by(|a, b| ctx.sc.name(*a).cmp(ctx.sc.name(*b)));
        let mut keys: Vec<(ObjectId, Vec<f64>, Vec<f64>)> = Vec::with_capacity(hers.len());
        for o in hers {
            let was = base_values(&mut ctx.sc, o.into(), "hide_render", 0, &frames)?;
            ensure!(was.len() == frames.len(), "hide_render: a value for every frame");
            if was.iter().all(|w| *w >= 0.5) {
                continue; // never drawn anyway
            }
            let (mut at, mut hidden, mut last) = (Vec::new(), Vec::new(), None);
            for ((f, w), out) in frames.iter().zip(&was).zip(&outside) {
                let hide = *w >= 0.5 || *out;
                if last != Some(hide) {
                    at.push(*f);
                    hidden.push(f64::from(u8::from(hide)));
                    last = Some(hide);
                }
            }
            keys.push((o, at, hidden));
        }
        let writes: Vec<KeyWrite> = keys
            .iter()
            .map(|(owner, frames, values)| KeyWrite {
                owner: (*owner).into(),
                path: "hide_render",
                index: 0,
                frames,
                values,
                options: KeyOptions::interp(Interp::Constant),
            })
            .collect();
        ctx.sc.key_many(&writes)?;
        out.insert(name.to_owned(), keys.len().into());
    }
    Ok(out)
}
