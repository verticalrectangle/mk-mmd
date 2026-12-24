//! The props stage's guard against blocky props (docs/AGENTS.md: Modelling props): what a render shows of a library prop is
//! measured ([`mk_build::form`], the maths of the `form` check), and one over its limit gets a line in the log.
//!
//! The card says what is fair: `form_max` the limit (a thing that is a box by nature says 0.7; 1 or more switches the guard
//! off), `form_exempt` the objects that are architecture or graphic layers (as those tagged `mk_form_exempt`). Models and
//! appended files are someone else's modelling and not measured, nor are sets. Results are cached by the evaluated geometry
//! in the prop's own frame.

use crate::ctx::Ctx;
use crate::prop::Prop;
use anyhow::Result;
use glam::{DMat4, DVec3};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, g, to_toml};
use mk_build::form;
use mk_scene::{Collection, ObjectId, Scene, Val};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// A bigger prop is no prop but a scene: skipped, said in the log.
const MAX_TRIANGLES: usize = 600_000;
/// Counts in the cache's key: raise it when [`mk_build::form`] gives other numbers.
const VERSION: f64 = 1.0;

/// How blocky a prop is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Form {
    pub form: f64,
    /// Its worst part, in a phrase.
    pub worst: Option<String>,
}

fn truthy(v: Option<&Val>) -> bool {
    !matches!(v, None | Some(Val::Null | Val::Bool(false) | Val::Int(0)))
}

/// Whether a render shows an object: no collider's shape, not hidden (itself or all its collections), seen by the camera.
fn rendered(sc: &Scene, ob: ObjectId) -> bool {
    let o = &sc[ob];
    let hidden = |c: &String| sc.find::<Collection>(c).is_some_and(|c| sc[c].hide_render);
    !truthy(o.custom.0.get("mk_collider"))
        && !o.hide_render
        && o.props.0.get("visible_camera") != Some(&Val::Bool(false))
        && (o.collections.is_empty() || !o.collections.iter().all(hidden))
}

/// The geometry under `root` a render shows, in name order, characters left out.
fn visible(sc: &mut Scene, root: ObjectId, out: &mut Vec<ObjectId>) {
    let mut kids = sc.children(root);
    kids.sort_by(|&a, &b| sc[a].name.cmp(&sc[b].name));
    for c in kids {
        let o = &sc[c];
        if o.kind == "EMPTY" && matches!(o.custom.0.get("mmd_type"), Some(Val::Int(2))) {
            continue;
        }
        if matches!(o.kind.as_str(), "MESH" | "CURVE" | "SURFACE" | "FONT" | "META") && rendered(sc, c) {
            out.push(c);
        }
        visible(sc, c, out);
    }
}

/// Modifiers as a render evaluates them: (modifier, setting, value for the render, the viewport's).
fn render_settings(sc: &Scene, ob: ObjectId) -> Vec<(usize, &'static str, Val, Val)> {
    let mut out = Vec::new();
    for (i, m) in sc[ob].modifiers.iter().enumerate() {
        let mut swap = |to: &'static str, from: &str| {
            if let (Some(a), Some(b)) = (m.props.0.get(to), m.props.0.get(from))
                && a != b
            {
                out.push((i, to, b.clone(), a.clone()));
            }
        };
        swap("show_viewport", "show_render");
        if matches!(m.kind.as_str(), "SUBSURF" | "MULTIRES") {
            swap("levels", "render_levels");
        }
    }
    out
}

/// A prop's form (from the cache when its geometry is unchanged); None when there is nothing to judge.
fn measure(ctx: &mut Ctx, prop: &Prop, card: &toml::Table) -> Result<Option<Form>> {
    let mut obs = Vec::new();
    visible(&mut ctx.sc, prop.root, &mut obs);
    let (mut v, mut t, mut owner) = (Vec::<DVec3>::new(), Vec::<[u32; 3]>::new(), Vec::<u32>::new());
    for (j, &ob) in obs.iter().enumerate() {
        let swaps = render_settings(&ctx.sc, ob);
        for (i, key, render, _) in &swaps {
            ctx.sc.edit(ob).modifiers[*i].props.0.insert(key, render.clone());
        }
        let got = ctx.sc.mesh(ob, None);
        for (i, key, _, own) in swaps {
            ctx.sc.edit(ob).modifiers[i].props.0.insert(key, own);
        }
        let me = got?;
        let m = DMat4::from(me.matrix_world);
        let (base, turned) = (v.len() as u32, m.determinant() < 0.0);
        v.extend(me.vertices.iter().map(|p| m.transform_point3(DVec3::from_array(p.map(f64::from)))));
        // mirrored by a negative scale: the normals stay outward
        t.extend(me.rest.triangle_verts().map(|[a, b, c]| if turned { [c + base, b + base, a + base] } else { [a + base, b + base, c + base] }));
        owner.resize(t.len(), j as u32);
    }
    if t.is_empty() {
        return Ok(None);
    }
    if t.len() > MAX_TRIANGLES {
        ctx.log(format_args!("form prop {}: not measured, {} triangles", prop.name.repr(), t.len()));
        return Ok(None);
    }
    let v = form::to_frame(&v, &ctx.sc.world(prop.root)?.into());
    let names: Vec<String> = obs.iter().map(|&o| ctx.sc[o].name.clone()).collect();
    let tagged: HashSet<String> =
        obs.iter().filter(|&&o| truthy(ctx.sc[o].custom.0.get("mk_form_exempt"))).map(|&o| ctx.sc[o].name.clone()).collect();
    let exempt: Vec<String> = form::card_exempt(&names, &tagged, card).into_iter().map(str::to_owned).collect();
    if exempt.len() == names.len() {
        return Ok(None);
    }
    let params: Vec<f64> = std::iter::once(VERSION).chain(names.iter().map(|n| f64::from(u8::from(exempt.contains(n))))).collect();
    let key = form::fingerprint(&v, &t, &owner, &names, &params);
    if let Some(f) = ctx.cache.load_json("form", &key)? {
        return Ok(Some(f));
    }
    let r = form::analyse(&v, &t, &owner, &names, &exempt, &form::Limits::default());
    let f = Form { form: py_round(r.score, 4), worst: form::headline(&r) };
    ctx.cache.save_json("form", &key, &f)?;
    Ok(Some(f))
}

/// Measure a built prop (`card_ref` is its `[[prop]] card`) and warn when it is blockier than its card allows. A problem
/// while measuring is said in the log and fails nothing. None when the prop is not measured.
pub fn guard(ctx: &mut Ctx, prop: &Prop, card_ref: &str) -> Option<(Form, f64)> {
    let keys = ["form_max", "form_exempt", "builder"];
    let card: toml::Table = keys.iter().filter_map(|k| Some(((*k).to_owned(), to_toml(prop.card.get(*k)?)?))).collect();
    let limit = form::card_limit(&card);
    if limit >= 1.0 || !form::is_library(card_ref, &card) {
        return None;
    }
    match measure(ctx, prop, &card) {
        Ok(f) => {
            let f = f?;
            if f.form > limit {
                let line = format!("prop {}: form {:.2} > {} ({})", prop.name.repr(), f.form, g(limit), f.worst.as_deref().unwrap_or("None"));
                ctx.warn(line);
            }
            Some((f, limit))
        }
        Err(e) => {
            ctx.log(format_args!("form prop {}: not measured ({e})", prop.name.repr()));
            None
        }
    }
}
