//! blocktype: type set in toy alphabet blocks (docs/design.md: Text, Block type), for a `[[text]]` with
//! `lyrics = {style = "blocks"}` (the sung words) or with `text` and `blocks = {...}` (a label). [`mk_build::blocktype`]
//! decides the blocks; this module makes an empty where the panel is, scaled so that a block's edge is 1, and under it an
//! object a block, keyed, blocks with one letter sharing a mesh. The letters never reach a log line, an error, a report or a
//! property: a block carries `mk_lyric = [line, word]` and `mk_block = letter`.

use crate::text::mats::{Role, block};
use crate::text::place::{place, times};
use crate::text::{Desk, add_material, hexof, named, of_text, words};
use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_base::table::number;
use mk_base::text::screen::{negative, screen};
use mk_base::xf::Matrix4;
use mk_build::blocktype::{self as bt, Block, Flat, Key, MeshSpec, Stage};
use mk_build::typed::face::Face;
use mk_ctx::Ctx;
use mk_scene::{CollectionId, Data, IdRef, Interp, Keys, MaterialId, MeshData, MeshId, Object, ObjectId, Scene, Val};
use serde_json::{Value as Json, json};
use std::collections::HashMap;
use std::sync::Arc;
use toml::Table;

/// Bytes Blender keeps of a name.
const MAX_OBJECT: usize = 63;

/// What the block entries of a build share.
#[derive(Default)]
pub(crate) struct Shared {
    materials: HashMap<(String, Role, u64, u64), MaterialId>,
    meshes: Vec<(String, Arc<MeshSpec>, MeshId)>,
}

/// The slots of a block's mesh: wood, a paint a face, the letters' ink, then its pictures' colours.
fn role(slot: usize) -> Role {
    match slot {
        0 => Role::Wood,
        1..7 => Role::Paint,
        7 => Role::Ink,
        _ => Role::Picture,
    }
}

fn mesh_of(face: &Face, spec: &MeshSpec, cap: f64) -> Result<MeshData> {
    let glyph = |c: &str| {
        let g = face.glyph(c.chars().next()?);
        g.bounds.map(|_| Flat { v: g.filled.points.clone(), t: g.filled.tris.clone() })
    };
    let m = bt::block_mesh(spec, &glyph, cap);
    let mut d = MeshData::from_faces(m.v.iter().map(|p| p.as_vec3().to_array()).collect(), &m.sizes, m.loops)?;
    d.material_index = m.mats.iter().map(|&s| s as i32).collect();
    d.corner_normals = m.normals.iter().map(|n| n.as_vec3().to_array()).collect();
    d.custom_normals = true;
    Ok(d)
}

fn key(sc: &mut Scene, ob: ObjectId, path: &str, index: i32, keys: &[Key]) -> Result<()> {
    let action = sc.action_for(Data::from(ob), None)?;
    let c = sc.curve_in(action, path, index, None)?;
    let n = keys.len();
    sc.put(c, &Keys {
        frame: keys.iter().map(|k| k.frame).collect(),
        value: keys.iter().map(|k| k.value).collect(),
        interp: keys.iter().map(|k| if k.held { Interp::Constant } else { Interp::Linear } as u8).collect(),
        left: vec![[0.0; 2]; n],
        right: vec![[0.0; 2]; n],
        ..Keys::default()
    })
}

fn key_block(sc: &mut Scene, ob: ObjectId, b: &Block, frame0: i64) -> Result<()> {
    let c = bt::channels(b, frame0);
    let paths = [("location", &c.location[..]), ("rotation_quaternion", &c.rotation[..]), ("scale", &c.scale[..])];
    for (path, curves) in paths {
        for (i, k) in curves.iter().enumerate() {
            key(sc, ob, path, i as i32, k)?;
        }
    }
    Ok(())
}

/// Builds an entry set in blocks for one output; its report: numbers alone.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build(ctx: &mut Ctx, desk: &mut Desk, coll: CollectionId, name: &str, spec: &Table, output: Option<&str>, multi: bool) -> Result<Json> {
    let at = format!("text {}", name.repr());
    let of = |e| of_text(name, e);
    let on_screen = screen(spec).map_err(of)?.is_some();
    if negative(spec).map_err(of)? {
        bail!(
            "{at}: negative does not apply to blocks (toy blocks are painted solids: their coverage is a shape, not type to \
             invert); drop negative or blocks"
        );
    }
    let options = bt::options(spec, on_screen).map_err(of)?;
    let placed = place(ctx, name, spec, output).map_err(of)?;
    let tl = if spec.contains_key("lyrics") { Some(words::timeline(ctx, desk, name, spec)?) } else { None };
    let hits = if options.hits.is_empty() { None } else { Some(words::hits(ctx, name, "blocks.hits", "blocks.hits")?) };
    let face = desk.face(ctx, spec.get("font")).map_err(of)?;
    let cap = ['E', 'H'].into_iter().find_map(|c| face.glyph(c).bounds).map(|[lo, hi]| hi.y - lo.y);
    let cap = cap.ok_or_else(|| anyhow!("{at}: the font has neither E nor H to take a cap height from"))?;
    let draws = |c: &str| c.chars().next().is_some_and(|c| face.glyph(c).bounds.is_some());
    let up = placed.frame[1][3];
    let stage = Stage {
        fps: ctx.fps,
        frame0: ctx.frame0,
        tl: tl.as_deref(),
        panel: placed.panel,
        picture: on_screen.then_some([0.5 - up, -0.5 - up]),
        hits: hits.as_ref(),
        end: Some(ctx.end - ctx.frame0 + 1),
        screen: on_screen,
        draws: Some(&draws),
    };
    let plan = bt::plan(spec, &stage).map_err(of)?;
    if plan.blocks.is_empty() {
        bail!("{at}: no block is ever on screen (every word lands after the cut)");
    }
    let suffix = output.filter(|_| multi).map_or(String::new(), |o| format!("@{o}"));
    let ename = format!("{name}{suffix}");
    let free = |sc: &Scene, n: &str| match sc.find::<Object>(n) {
        Some(_) => bail!("{at}: an object named {} exists already", n.repr()),
        None => Ok(()),
    };
    free(&ctx.sc, &ename)?;
    let n = |k: &str, d: f64| spec.get(k).map_or(Ok(d), |v| number(v, format_args!("{at}: {k}")));
    // the screen layer is drawn with the lights off
    let glow = n("glow", if on_screen { 1.0 } else { 0.3 })?;
    let lit = if on_screen { 0.0 } else { n("lit", 1.0)? };
    if !(0.0..=1.0).contains(&lit) || glow < 0.0 {
        bail!("{at}: lit is a share of the scene's light, 0..1, and glow at least 0");
    }

    let root = ctx.sc.make_object(&ename, None, Some(coll), None)?;
    let m = plan.matrix.transpose().to_cols_array_2d();
    placed.hang(&mut ctx.sc, root, &Matrix4::from(times(&placed.frame, &m)))?;
    let o = ctx.sc.edit(root);
    o.props.0.set("empty_display_size", 0.5);
    let aspect = output.filter(|_| multi);
    if let Some(a) = aspect {
        named(o, "mk_aspect", a);
    }

    // the letters new to this build, side by side
    let mut todo: Vec<(Arc<MeshSpec>, usize)> = Vec::new();
    for b in &plan.blocks {
        let had = desk.blocks.meshes.iter().any(|(f, s, _)| *f == face.name && *s == b.mesh);
        if !had && !todo.iter().any(|(s, _)| *s == b.mesh) {
            todo.push((b.mesh.clone(), b.colors.len()));
        }
    }
    use rayon::prelude::*;
    let made: Vec<MeshData> = todo.par_iter().map(|(s, _)| mesh_of(&face, s, cap)).collect::<Result<_>>()?;
    for ((spec, slots), data) in todo.into_iter().zip(made) {
        let id = ctx.sc.make_mesh_data(&format!("mk_block_{}", desk.blocks.meshes.len()), data, &vec![None; slots])?;
        desk.blocks.meshes.push((face.name.clone(), spec, id));
    }

    struct Seen {
        lyric: Option<[i64; 2]>,
        blocks: usize,
        land: i64,
        frames: [i64; 2],
    }
    let mut per_word: Vec<Seen> = Vec::new();
    for b in &plan.blocks {
        let oname = format!("{name}_{}{suffix}", b.tag);
        if oname.len() > MAX_OBJECT {
            bail!(
                "{at}: the block name {} takes {} bytes (UTF-8), over {MAX_OBJECT}: shorten the entry's name",
                oname.repr(),
                oname.len()
            );
        }
        free(&ctx.sc, &oname)?;
        let mesh = desk.blocks.meshes.iter().find(|(f, s, _)| *f == face.name && *s == b.mesh).expect("made above").2;
        let mut slots = Vec::with_capacity(b.colors.len());
        for (i, colour) in b.colors.iter().enumerate() {
            let hex = hexof(&ctx.palette, colour).map_err(|e| anyhow!("{at}: blocks: {e}"))?;
            let of = (hex, role(i), np::py_round(glow, 4).to_bits(), np::py_round(lit, 4).to_bits());
            let m = match desk.blocks.materials.get(&of) {
                Some(m) => *m,
                None => {
                    let m = add_material(ctx, &block(&of.0, of.1, glow, lit))?;
                    *desk.blocks.materials.entry(of).or_insert(m)
                }
            };
            slots.push(ctx.sc.name(m).to_owned());
        }
        let ob = ctx.sc.make_object(&oname, Some(mesh.into()), Some(coll), Some(root))?;
        ctx.sc.set_rotation_mode(ob, "QUATERNION");
        let (on, off) = (ctx.frame0 + b.on, ctx.frame0 + b.off);
        let o = ctx.sc.edit(ob);
        for (slot, name) in o.material_slots.iter_mut().zip(slots) {
            slot.link = "OBJECT".into();
            slot.material = Some(name);
        }
        if let Some(m) = o.material_slots.first().and_then(|s| s.material.clone()) {
            o.props.0.set("active_material", Val::from(IdRef { id_type: "MATERIAL".into(), name: m, library: None }));
        }
        named(o, "mk_block", b.char as i64);
        if let Some(l) = b.lyric {
            named(o, "mk_lyric", Val::from(json!(l)));
        }
        if let Some(a) = aspect {
            named(o, "mk_aspect", a);
        }
        if on_screen {
            named(o, "mk_screen", 1i64);
            o.hide_render = true;
            o.hide_viewport = true;
            named(o, "mk_show", Val::from(json!([on, off])));
        }
        key_block(&mut ctx.sc, ob, b, ctx.frame0)?;
        let land = ctx.frame0 + b.land;
        match per_word.iter_mut().find(|w| w.lyric == b.lyric) {
            Some(w) => {
                w.blocks += 1;
                w.land = w.land.min(land);
                w.frames = [w.frames[0].min(on), w.frames[1].max(off)];
            }
            None => per_word.push(Seen { lyric: b.lyric, blocks: 1, land, frames: [on, off] }),
        }
    }
    ctx.texts.insert(ename.clone(), root);

    let mut s = serde_json::to_value(&plan.summary)?;
    for k in ["first_frame", "last_frame", "cut_frame"] {
        if let Some(f) = s[k].as_i64() {
            s[k] = (f + ctx.frame0).into();
        }
    }
    let mut put = |k: &str, v: Json| s[k] = v;
    put("on", placed.label.into());
    put("font", face.name.as_str().into());
    put("edge", np::py_round(plan.edge, 6).into());
    put("panel", json!(placed.panel));
    put("object", ename.as_str().into());
    let words: Vec<Json> = per_word.iter().map(|w| {
        let mut row = json!({"blocks": w.blocks, "land": w.land, "frames": w.frames});
        if let Some(l) = w.lyric {
            row["lyric"] = json!(l);
        }
        row
    }).collect();
    put("per_word", words.into());
    let gone = s["cut_frame"].as_i64().map_or(String::new(), |f| format!(", gone by {f}"));
    let moves: usize = plan.summary.moves.values().sum();
    let moves = if moves > 0 { format!(", {moves} move(s) on hits") } else { String::new() };
    let tumbles = plan.summary.tumbles.len();
    let tumbles = if tumbles > 0 { format!(", {tumbles} tumble(s)") } else { String::new() };
    ctx.log(format_args!(
        "blocks {ename} {} block(s) of {} word(s), lands Blender frames {}..{}{gone}, edge {}{moves}{tumbles}",
        plan.summary.blocks,
        plan.summary.words,
        s["first_frame"],
        s["last_frame"],
        np::py_round(plan.edge, 4)
    ));
    Ok(s)
}

