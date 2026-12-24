//! lights: `[[light]]` entries and the `[look]` colour management (docs/design.md: Lights and the look). Grade A.

use crate::camera::mount;
use anyhow::{Result, anyhow, bail, ensure};
use mk_base::palette::{linear, resolve};
use mk_base::pyjson::{Repr, Style, dumps, sorted};
use mk_base::xf::{Axis, Matrix4, Track, Vector3};
use mk_build::lookspan;
use mk_ctx::prop::vec3;
use mk_ctx::{Ctx, Report, Table, Target};
use mk_scene::{Data, KeyOptions, Request, Scene, Then, Val};
use serde_json::{Value, json};

const KINDS: [(&str, &str); 4] = [("point", "POINT"), ("spot", "SPOT"), ("area", "AREA"), ("sun", "SUN")];

// ------------------------------------------------------------------------------------------------ colour management
/// The looks Blender has for a view transform, after `None`.
fn looks(view: &str) -> Vec<String> {
    const CONTRASTS: [&str; 9] = [
        "Punchy", "Greyscale", "Very High Contrast", "High Contrast", "Medium High Contrast", "Base Contrast",
        "Medium Low Contrast", "Low Contrast", "Very Low Contrast",
    ];
    const PLAIN: [&str; 7] = [
        "Very High Contrast", "High Contrast", "Medium High Contrast", "Medium Contrast", "Medium Low Contrast", "Low Contrast",
        "Very Low Contrast",
    ];
    let named = std::iter::once("None".to_owned());
    match view {
        "AgX" | "False Color" => named.chain(CONTRASTS.iter().map(|c| format!("{view} - {c}"))).collect(),
        _ => named.chain(PLAIN.iter().map(|c| (*c).to_owned())).collect(),
    }
}

/// Blender's look for a contrast's name (with AgX the `AgX - ` before it is optional), or why there is none.
fn contrast(view: &str, name: &str) -> Result<String, String> {
    let look = if name.starts_with("AgX") || view != "AgX" { name.to_owned() } else { format!("AgX - {name}") };
    let known = looks(view);
    if known.contains(&look) { Ok(look) } else { Err(format!("enum \"{look}\" not found in ({})", known.iter().map(Repr::repr).collect::<Vec<_>>().join(", "))) }
}

/// The view settings a `[[look.span]]` changes.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
struct View {
    look: String,
    exposure: f64,
    gamma: f64,
}

impl View {
    /// As the scene keeps numbers: 32 bits, in Blender's ranges.
    fn new(look: String, exposure: f64, gamma: f64) -> View {
        let single = |v: f64| f64::from(v as f32);
        View { look, exposure: single(exposure.clamp(-32.0, 32.0)), gamma: single(gamma.clamp(0.0, 5.0)) }
    }
}

fn colour_management(ctx: &mut Ctx) -> Result<Table> {
    let none = Table::new();
    let look = ctx.data.get("look").and_then(Value::as_object).unwrap_or(&none);
    let number = |k: &str, default: f64| match look.get(k) {
        None => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| anyhow!("[look] {k} = {}: a number", v.repr())),
    };
    let text = |k: &str| look.get(k).filter(|v| !v.is_null()).map(|v| v.as_str().ok_or_else(|| anyhow!("[look] {k} = {}: a name", v.repr())));
    let view = text("view").transpose()?.unwrap_or("AgX").to_owned();
    let views = ["Standard", "Khronos PBR Neutral", "AgX", "Filmic", "Filmic Log", "False Color", "Raw"];
    ensure!(views.contains(&view.as_str()), "[look] view = {}: one of {}", view.repr(), views.join(", "));
    let was = ctx.sc.info().view_settings.0.get("look").and_then(Val::as_str).unwrap_or("None").to_owned();
    let chosen = match text("contrast").transpose()?.filter(|c| !c.is_empty()) {
        Some(c) => contrast(&view, c).map_err(|e| anyhow!("[look] contrast = {}: {e}", c.repr()))?,
        None if looks(&view).contains(&was) => was,
        None => "None".into(),
    };
    let base = View::new(chosen, number("exposure", 0.0)?, number("gamma", 1.0)?);
    ctx.sc.set_setting("view_settings.view_transform", view.as_str())?;
    ctx.sc.set_setting("view_settings.look", base.look.as_str())?;
    ctx.sc.set_setting("view_settings.exposure", base.exposure)?;
    ctx.sc.set_setting("view_settings.gamma", base.gamma)?;
    let mut out = Table::new();
    out.insert("view".into(), view.as_str().into());
    out.insert("look".into(), base.look.as_str().into());
    out.insert("exposure".into(), base.exposure.into());
    let spans = look_spans(ctx, &view, &base)?;
    if !spans.is_empty() {
        out.insert("spans".into(), spans.into());
    }
    Ok(out)
}

/// `[[look.span]]`: each span's look is `[look]`'s with what the span sets. The spans as applied are kept with `[look]`'s own
/// in `mk_look_spans`, what the bake draws each frame's look from.
fn look_spans(ctx: &mut Ctx, view: &str, base: &View) -> Result<Vec<Value>> {
    let last = ctx.frame0 + (ctx.duration * ctx.fps).round_ties_even() as i64 - 1;
    let table = ctx.project.data.get("look").and_then(|l| l.get("span"));
    let spans = lookspan::normalize(table, ctx.fps, ctx.frame0, last)?;
    if spans.is_empty() {
        return Ok(Vec::new());
    }
    let mut applied = Vec::with_capacity(spans.len());
    for s in &spans {
        let look = match &s.contrast {
            Some(c) => contrast(view, c).map_err(|why| anyhow!("look span {}: contrast = {}: {why}", s.index, c.repr()))?,
            None => base.look.clone(),
        };
        let v = View::new(look, s.exposure.unwrap_or(base.exposure), s.gamma.unwrap_or(base.gamma));
        applied.push(json!({"frames": [s.from, s.to - 1], "look": v.look, "exposure": v.exposure, "gamma": v.gamma}));
    }
    ctx.sc.set_setting("[\"mk_look_spans\"]", dumps(&json!({"base": base, "spans": applied}), Style::PLAIN)?.as_str())?;
    Ok(applied)
}

// ------------------------------------------------------------------------------------------------ the lights
/// A `[[light]]`, read.
struct Lamp {
    name: String,
    kind: &'static str,
    said: &'static str,
    /// The palette's slot or the hex colour it names.
    colour: String,
    /// Its settings in the scene, in the order they are written.
    settings: Vec<(&'static str, Val)>,
    mount: Option<String>,
    at: Vector3,
    look: Option<Target>,
    /// Clip seconds, times the power.
    keys: Vec<[f64; 2]>,
}

fn lamp(ctx: &mut Ctx, spec: &Table) -> Result<Lamp> {
    let name = spec.get("name").and_then(Value::as_str).ok_or_else(|| anyhow!("a [[light]] without a `name`"))?;
    let who = format!("light {}", name.repr());
    let number = |t: &Table, k: &str, default: f64| match t.get(k) {
        None => Ok(default),
        Some(v) => v.as_f64().ok_or_else(|| anyhow!("{who}: {k} = {}: a number", v.repr())),
    };
    let text = |k: &str| match spec.get(k).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(v) => v.as_str().map(Some).ok_or_else(|| anyhow!("{who}: {k} = {}: a name", v.repr())),
    };
    let kind = spec.get("kind").map_or(Some("point"), Value::as_str);
    let Some(&(said, kind)) = KINDS.iter().find(|k| Some(k.0) == kind) else {
        bail!("{who}: kind must be one of {}", sorted(KINDS.iter().map(|k| k.0)));
    };
    let colour = text("color")?.unwrap_or("text").to_owned();
    let mut settings: Vec<(&'static str, Val)> = Vec::new();
    let mut set = |k: &'static str, v: Val| settings.push((k, Scene::clamped(&format!("light/{kind}"), k, v)));
    set("color", linear(resolve(&colour, &ctx.palette)?)?.into());
    set("energy", number(spec, "power", 40.0)?.into());
    set("use_shadow", spec.get("shadow").is_none_or(|v| v.as_bool().unwrap_or_else(|| v.as_f64() != Some(0.0))).into());
    for (k, of, default) in [("specular_factor", "specular", 1.0), ("diffuse_factor", "diffuse", 1.0), ("volume_factor", "volume", 0.0)] {
        set(k, number(spec, of, default)?.into());
    }
    let none = Table::new();
    if matches!(said, "point" | "spot") {
        set("shadow_soft_size", number(spec, "size", 0.1)?.into());
    }
    if said == "spot" {
        let spot = spec.get("spot").and_then(Value::as_object).unwrap_or(&none);
        set("spot_size", number(spot, "angle", 45.0)?.to_radians().into());
        set("spot_blend", number(spot, "blend", 0.3)?.into());
    }
    if said == "area" {
        match spec.get("size").and_then(Value::as_array) {
            Some(l) => {
                let side = |i: usize| l.get(i).and_then(Value::as_f64).ok_or_else(|| anyhow!("{who}: size = {}: [x, y]", l.repr()));
                set("shape", "RECTANGLE".into());
                set("size", side(0)?.into());
                set("size_y", side(1)?.into());
            }
            None => {
                set("shape", "SQUARE".into());
                set("size", number(spec, "size", 0.1)?.into());
            }
        }
    }
    if said == "sun" {
        set("angle", number(spec, "angle", 1.0)?.to_radians().into());
    }
    let mut keys = Vec::new();
    for k in spec.get("keys").and_then(Value::as_array).into_iter().flatten() {
        match k.as_array().map(Vec::as_slice) {
            Some([t, m]) if t.is_number() && m.is_number() => keys.push([t.as_f64().unwrap_or(0.0), m.as_f64().unwrap_or(0.0)]),
            _ => bail!("{who}: keys = [[t, multiplier], ...] (clip seconds): {}", k.repr()),
        }
    }
    keys.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let (name, mount) = (name.to_owned(), text("mount")?.filter(|m| !m.is_empty()).map(str::to_owned));
    let at = spec.get("at").map_or(Ok(Vector3::new(0.0, 0.0, 3.0)), vec3)?;
    let look = spec.get("look").filter(|l| !l.is_null()).map(|l| Target::read(ctx, l)).transpose()?;
    Ok(Lamp { name, kind, said, colour, settings, mount, at, look, keys })
}

pub fn run(ctx: &mut Ctx) -> Result<Report> {
    let mut out = Report::new();
    out.insert("look".into(), colour_management(ctx)?.into());
    let collection = ctx.sc.make_collection("Lights", None)?;
    ctx.sc.goto(ctx.frame0 as i32)?;
    let specs: Vec<Table> = ctx.entries("light").cloned().collect();
    let lamps = specs.iter().map(|s| lamp(ctx, s)).collect::<Result<Vec<_>>>()?;
    let mut req = Request::new(); // what they aim at, read where they are placed: on the first frame
    lamps.iter().filter_map(|l| l.look.as_ref()).for_each(|t| t.ask(&mut req));
    let got = if req.is_empty() { None } else { Some(ctx.sc.sample(&req, &[ctx.frame0 as f64], Then::Back)?) };
    let (down, up) = (Track { axis: Axis::Z, negative: true }, Axis::Y);
    for l in lamps {
        let ob = ctx.sc.make_light(&l.name, l.kind, Some(collection), None)?;
        let Some(Data::Light(data)) = ctx.sc.data(ob) else { bail!("light {}: no light data", l.name.repr()) };
        let bag = &mut ctx.sc.edit(data).props.0;
        l.settings.into_iter().for_each(|(k, v)| bag.set(k, v));
        let power = bag.get("energy").and_then(Val::as_f64).unwrap_or(0.0);
        let on = l.mount.as_deref().map(|m| mount(ctx, m)).transpose()?;
        let at = match on {
            Some(m) => ctx.sc.world(m)? * l.at,
            None => l.at,
        };
        let aim = match (&l.look, &got) {
            (Some(Target::Fixed(p)), _) => *p - at,
            (Some(t), Some(got)) => t.points(got)?[0] - at,
            _ => Vector3::new(0.0, 0.0, -1.0),
        };
        let turned = Matrix4::from_translation(at) * aim.to_track_quat(down, up)?.to_matrix().to_4x4();
        if on.is_some() {
            ctx.sc.set_parent(ob, on)?;
        }
        ctx.sc.place(ob, &turned, None)?;
        if !l.keys.is_empty() {
            let frames: Vec<f64> = l.keys.iter().map(|k| ctx.frame(k[0])).collect();
            let values: Vec<f64> = l.keys.iter().map(|k| power * k[1]).collect();
            ctx.sc.key(data, "energy", 0, &frames, &values, KeyOptions::default())?;
        }
        out.insert(l.name.clone(), json!({"kind": l.said, "color": l.colour, "power": power, "mount": l.mount}));
        ctx.log(format_args!("light {} {}", l.name, l.said));
    }
    Ok(out)
}
