//! Handwriting on a page that appears behind the nib (docs/design.md: Text, Ink): the strokes as one flat ribbon on the
//! page's surface, each point carrying the second the nib passes it, shown once the object's keyed clock has passed it.

use super::make::{add_material, rgb};
use super::mats::{self, CLOCK};
use super::place::{Placed, numbers, rootward, surface};
use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec2};
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use mk_base::table::number;
use mk_base::text::typeset::surface_matrix;
use mk_base::xf::Matrix4;
use mk_build::ink::{self, LIFT, Nib, Stroke, WIDTH};
use mk_build::pentrack::Track;
use mk_ctx::Ctx;
use mk_ctx::keys::{How, key_prop};
use mk_scene::{Attribute, AttributeData, CollectionId, Domain, MeshData, Object};
use serde_json::{Value as Json, json};
use toml::{Table, Value};

const KNOWN: [&str; 10] = ["strokes", "track", "on", "width", "lift", "color", "dry", "glossy", "from", "to"];
/// Seconds fresh ink stays glossy.
const DRY: f64 = 0.55;
/// A track's nib is on the paper within this of it (m).
const TOUCH: f64 = 0.001;
/// How far a strokes file's page may be off the surface (mm).
const PAGE_TOL: f64 = 1.0;

/// The runs of a pen track with the nib down, read on the surface whose frame in the world is `world`.
fn from_track(ctx: &Ctx, at: &str, name: &str, world: DMat4, size: [f64; 2]) -> Result<Vec<Stroke>> {
    let path = if name.ends_with(".json") { name.into() } else { format!("tracks/{name}.json") };
    let read = || -> Result<Vec<Stroke>> {
        let track = Track::load(&ctx.path(&path), "target")?;
        let doc: Json = serde_json::from_slice(&mk_base::reads::read(ctx.path(&path))?)?;
        let down: Option<Vec<bool>> = doc["down"].as_array()
            .map(|l| l.iter().map(|v| v.as_bool().unwrap_or_else(|| v.as_f64().is_some_and(|x| x != 0.0))).collect());
        let down = down.filter(|d| d.len() == track.frames.len())
            .ok_or_else(|| anyhow!("needs a `down` flag (1 while the pen is down) for every frame"))?;
        let home = world.inverse();
        let local: Vec<_> = track.pos.iter().map(|p| home.transform_point3(*p)).collect();
        let t: Vec<f64> = track.frames.iter().map(|f| ctx.time(*f)).collect();
        let p: Vec<DVec2> = local.iter().map(|p| ink::to_page(p.truncate(), size)).collect();
        let on: Vec<bool> = down.iter().zip(&local).map(|(d, p)| *d && p.z.abs() <= TOUCH).collect();
        ink::from_track(&t, &p, &on)
    };
    read().map_err(|e| anyhow!("{at}: track {}: {e}", name.repr()))
}

/// Builds an entry with `ink = {...}`; its report.
pub(crate) fn build(ctx: &mut Ctx, coll: CollectionId, spec: &Table) -> Result<Json> {
    let name = spec.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or_else(|| anyhow!("[[text]] needs a name"))?;
    let at = format!("ink {}", name.repr());
    let extra: Vec<&str> = spec.keys().map(String::as_str).filter(|k| !["name", "ink"].contains(k)).collect();
    if !extra.is_empty() {
        bail!("{at}: unknown keys {} next to `ink` (everything goes inside ink = {{...}})", sorted(extra));
    }
    let Some(t) = spec.get("ink").and_then(Value::as_table) else {
        bail!("{at}: `ink` must be a table such as {{strokes = \"tracks/ink.json\", on = \"page\"}}");
    };
    let unknown: Vec<&str> = t.keys().map(String::as_str).filter(|k| !KNOWN.contains(k)).collect();
    if !unknown.is_empty() {
        bail!("{at}: unknown keys {} (known: {})", sorted(unknown), sorted(KNOWN));
    }
    let Some(on) = t.get("on").and_then(Value::as_str).filter(|s| !s.is_empty()) else {
        bail!("{at}: `on` = \"<prop>:<surface>\" says which surface to write on");
    };
    if ctx.sc.find::<Object>(name).is_some() {
        bail!("{at}: an object of that name exists already");
    }
    let n = |k: &str| t.get(k).map(|v| number(v, "").map_err(|_| anyhow!("{at}: width, lift, dry, from and to are numbers"))).transpose();
    let (width, lift, dry) = (n("width")?.unwrap_or(WIDTH), n("lift")?.unwrap_or(LIFT), n("dry")?.unwrap_or(DRY));
    let (lo, hi) = (n("from")?, n("to")?);
    let wet = t.get("glossy").is_none_or(mk_base::table::truthy) && dry > 0.0;
    if width <= 0.0 || lift < 0.0 || dry < 0.0 {
        bail!("{at}: width must be positive, lift and dry not negative");
    }
    let colour = t.get("color").map_or_else(|| "pine".into(), |c| c.as_str().map_or_else(|| c.repr(), String::from));
    let colour_rgb = rgb(ctx, &colour).map_err(|e| anyhow!("{at}: {e}"))?;

    let placed = {
        let s = surface(ctx, &at, on)?;
        let what = |k: &str| format!("{at}: surface {}: {k}", s.name.repr());
        let up = s.card.get("up").map_or(Ok([0.0, 0.0, 1.0]), |v| numbers(v, &what("up")))?;
        let frame = surface_matrix(numbers(&s.card["center"], &what("center"))?, numbers(&s.card["normal"], &what("normal"))?, up, 0.0)?;
        let size = numbers(&s.card["size"], &what("size"))?;
        Placed { parent: Some(s.parent), carried: s.carried, frame, panel: Some(size), owner: s.owner, label: s.label }
    };
    let (parent, size) = (placed.parent.expect("a surface has a carrier"), placed.panel.expect("a surface has a size"));
    ctx.sc.update()?;
    let own = Matrix4::from(placed.frame);
    let own = if placed.carried { rootward(&mut ctx.sc, parent)? * own } else { own };
    let world: DMat4 = (ctx.sc.world(parent)? * own).into();

    let (strokes, source) = match (t.get("strokes"), t.get("track")) {
        (None, Some(track)) => {
            let track = track.as_str().map_or_else(|| track.repr(), String::from);
            (from_track(ctx, &at, &track, world, size)?, format!("track {track}"))
        }
        (Some(file), None) => {
            let file = file.as_str().ok_or_else(|| anyhow!("{at}: strokes = {}: expected a path", file.repr()))?;
            let (strokes, page) = ink::load(&ctx.path(file)).map_err(|e| anyhow!("{at}: {e}"))?;
            if let Some([w, h]) = page
                && ((w - size[0] * 1e3).abs() > PAGE_TOL || (h - size[1] * 1e3).abs() > PAGE_TOL)
            {
                bail!("{at}: the strokes were made for a {w} x {h} mm page but the surface is {} x {} mm", size[0] * 1e3, size[1] * 1e3);
            }
            (strokes, file.to_owned())
        }
        _ => bail!("{at}: give exactly one of `strokes` (the strokes file) and `track` (a pen track)"),
    };
    let strokes = ink::window(&strokes, lo, hi).map_err(|e| anyhow!("{at}: {e}"))?;
    if strokes.is_empty() {
        let span = match (lo, hi) {
            (Some(lo), Some(hi)) => format!(" written between {lo} and {hi} s"),
            (Some(lo), None) => format!(" written from {lo} s on"),
            (None, Some(hi)) => format!(" written up to {hi} s"),
            (None, None) => String::new(),
        };
        bail!("{at}: {source} has no ink{span}");
    }
    let rb = ink::ribbon(&strokes, size, Nib { width, lift, ..Nib::default() }).map_err(|e| anyhow!("{at}: {e}"))?;

    let mat = add_material(ctx, &mats::ink(&format!("{name}_ink"), colour_rgb, dry, wet))?;
    let verts = rb.verts.iter().map(|p| p.as_vec3().to_array()).collect();
    let mut mesh = MeshData::from_faces(verts, &vec![4; rb.faces.len()], rb.faces.concat())?;
    let tw = rb.tw.iter().map(|t| *t as f32).collect();
    mesh.attributes.push(Attribute { name: "tw".into(), domain: Domain::Point, data: AttributeData::Float(tw) });
    let sc = &mut ctx.sc;
    let data = sc.make_mesh_data(name, mesh, &[Some(mat)])?;
    let ob = sc.make_object(name, Some(data.into()), Some(coll), None)?;
    placed.hang(sc, ob, &Matrix4::from(placed.frame))?;
    let o = sc.edit(ob);
    o.props.0.set("visible_shadow", false);
    super::named(o, CLOCK, 0.0);
    let ends = [ctx.start as f64, ctx.end as f64];
    let times = ends.map(|f| ctx.time(f));
    key_prop(&mut ctx.sc, ob, &format!("[\"{CLOCK}\"]"), 0, &ends, &times, How::LINEAR)?;
    ctx.texts.insert(name, ob);
    let round = |v: f64, d: usize| np::py_round(v, d);
    let first = strokes.iter().map(|s| s.t[0]).fold(f64::INFINITY, f64::min);
    let last = strokes.iter().map(|s| s.t[s.t.len() - 1]).fold(f64::NEG_INFINITY, f64::max);
    Ok(json!({
        "on": placed.label, "source": source, "strokes": rb.strokes, "points": rb.points, "verts": rb.verts.len(),
        "faces": rb.faces.len(), "ink_mm": round(ink::length_mm(&strokes), 1), "t": [round(first, 3), round(last, 3)],
        "width_mm": round(width * 1e3, 3), "lift_mm": round(lift * 1e3, 3), "dry_s": if wet { dry } else { 0.0 }, "color": colour,
    }))
}
