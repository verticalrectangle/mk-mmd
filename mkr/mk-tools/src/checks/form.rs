//! `form`: how blocky a prop's modelled shapes are (docs/design.md: Form), by [`mk_build::form`] on the geometry a render
//! shows, in the prop's own frame.

use anyhow::{Result, bail};
use mk_base::np::py_round;
use mk_build::form::{self as fm, Limits, Report};
use serde_json::{Value, json};

use super::context::{Context, Table, list, number, round, words};
use super::need::{MeshAsk, Need};
use super::{Compute, Run};
use crate::common::matches;

const FIX: &str = "build visible forms from lofts, profiles and subdivision with creases (shell), bevel every \
                   visible hard edge, never stack cuboids; look at a --ref side-by-side sheet (docs/AGENTS.md: Modelling \
                   props)";
/// A measured thing wider than this (m) is no prop: the warning says so.
const FAR: f64 = 40.0;

/// `form_exempt` of the measured props' `card_extra` in the project's `[[prop]]` entries.
fn card_exempt(ctx: &Context, props: &[String]) -> Vec<String> {
    let Some(p) = ctx.project else { return vec![] };
    let own = p.entries("prop").filter(|e| e.get("name").and_then(toml::Value::as_str).is_some_and(|n| props.iter().any(|p| p == n)));
    own.filter_map(|e| e.get("card_extra")?.get("form_exempt")).flat_map(|v| words(Some(&mk_base::pyjson::from_toml(v)))).collect()
}

/// Rounded, never minus zero.
fn r(v: f64, n: usize) -> f64 {
    py_round(v, n) + 0.0
}

fn vec2(v: [f64; 3]) -> Value {
    json!(v.map(|x| r(x, 2)))
}

fn report(got: &Report, worst: usize) -> Table {
    let n = |v| round(v, 3);
    let parts: Vec<Value> = got.components.iter().take(worst).map(|c| {
        json!({"object": c.object, "part": c.part, "area_m2": r(c.area, 3), "share": r(c.share, 3), "boxiness": r(c.score, 3),
               "why": fm::why(c), "size_m": vec2(c.size), "at": vec2(c.at.to_array())})
    }).collect();
    let objects: Table = got.by_object.iter().take(worst).filter(|o| o.1.score > 0.01).map(|(nm, o)| {
        (nm.clone(), json!({"area_m2": r(o.area, 3), "share": r(o.share.unwrap_or(0.0), 3), "boxiness": r(o.score, 3)}))
    }).collect();
    let panels: Vec<Value> = got.patches.iter().take(worst).map(|p| {
        json!({"object": p.object, "area_m2": r(p.area, 3), "share": r(p.share, 3), "sharp_rim": r(p.rim, 2),
               "normal": vec2(p.normal.to_array()), "at": vec2(p.at.to_array())})
    }).collect();
    let mut d = Table::new();
    let mut put = |k: &str, v: Value| drop(d.insert(k.into(), v));
    put("cuboid", n(got.cuboid_share));
    put("flat", n(got.flat_share));
    put("hard_edges", n(got.hard_edge_share));
    put("flat_sharp", n(got.flat_hard_share));
    put("area_m2", json!(r(got.area, 2)));
    put("size_m", vec2(got.size));
    put("diameter_m", json!(r(got.diameter, 2)));
    put("objects", json!(got.objects));
    put("parts", json!(got.parts));
    put("triangles", json!(got.triangles));
    put("worst_parts", json!(parts));
    put("worst_objects", Value::Object(objects));
    put("sharp_panels", json!(panels));
    if !got.exempt.is_empty() {
        let e: Table = got.exempt.iter().map(|(n, o)| (n.clone(), json!({"area_m2": r(o.area, 3), "boxiness": r(o.score, 3)}))).collect();
        put("exempt", Value::Object(e));
    }
    if got.ignored > 0 {
        put("degenerate_triangles", json!(got.ignored));
    }
    if got.diameter > FAR {
        put("warning", json!(format!(
            "{:.0} m across is a scene, not a prop: parts far smaller than that are too small to be tested for boxes. Measure \
             its objects one by one (objects = [...])",
            got.diameter
        )));
    }
    if got.score > fm::HERO_MAX {
        put("fix", json!(FIX));
    }
    d
}

pub fn form<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (props, objects) = (list(args, "prop"), list(args, "objects"));
    if props.is_empty() && objects.is_empty() {
        bail!("form: give prop = \"name\" (a prop root: every object a render shows under it) or objects = [\"name\", ...]");
    }
    let frame = args.get("frame").and_then(Value::as_f64).map(|f| f as i64).or(ctx.project.map(|p| p.frame0));
    let k = need.mesh(MeshAsk { objects, props: props.clone(), exclude: list(args, "exclude"), frame });
    Ok(Box::new(move |run: &mut Run| {
        let m = run.data().mesh(k)?;
        if m.triangles.is_empty() {
            bail!("form: no visible geometry (colliders and objects hidden from render do not count)");
        }
        let turned;
        let (v, space) = match &m.roots[..] {
            [(_, root)] => {
                turned = fm::to_frame(&m.vertices, root);
                (&turned, "prop")
            }
            _ => (&m.vertices, "world"),
        };
        let mut patterns = list(args, "exempt");
        patterns.extend(card_exempt(ctx, &props));
        let exempt: Vec<String> =
            m.names.iter().filter(|n| m.exempt.contains(n) || patterns.iter().any(|p| matches(n, p))).cloned().collect();
        let own = Limits::default();
        let worst = number(args, "worst", 6.0)? as usize;
        let by = Limits {
            exempt_weight: number(args, "exempt_weight", own.exempt_weight)?,
            hard_deg: number(args, "hard_edge_deg", own.hard_deg)?,
            worst,
            ..own
        };
        let got = fm::analyse(v, &m.triangles, &m.owner, &m.names, &exempt, &by);
        let mut detail = Table::new();
        detail.insert("at_frame".into(), json!(m.frame));
        detail.insert("space".into(), json!(space));
        detail.extend(report(&got, worst));
        Ok((got.score, detail))
    }))
}
