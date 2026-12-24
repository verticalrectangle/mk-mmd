//! The straps of worn props (docs/design.md: Playing a worn guitar): every prop whose wear `strap` has not `sim = false`. Where
//! the strap lies on its wearer her skin carries it, at the buttons the prop holds it, and the runs between hang with the
//! strap's `slack`, swing and settle. The band's mesh is then played from a point cache beside the scene
//! (`<scene>.wear/<strap>.pc2`, a Mesh Cache modifier), in place of the one stiff shape that rode the prop; the band's frames
//! are kept in the project's cache by the key of what makes them, so a build into another folder links them.

use super::{frames, table};
use anyhow::{Context, Result, anyhow, ensure};
use glam::{DMat4, DVec3};
use mk_base::cache::Key;
use mk_base::pyjson::Repr;
use mk_base::xf::Matrix4;
use mk_build::wear::{On, strap::band_mesh};
use mk_ctx::rig::{bone, rest};
use mk_ctx::solve::{Job, Kept, Solved};
use mk_ctx::{Ctx, StrapBand, Table};
use mk_scene::{ObjectId, Request, Sample};
use mkr_solve::strap::{Input, Spec};
use rayon::prelude::*;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const SUBSTEPS: usize = 8;
const SETTLE_S: f64 = 1.0;

pub struct Band {
    prop: String,
    strap: StrapBand,
    /// The prop's frame in the armature's at rest: the band was built there.
    at: DMat4,
    arm: ObjectId,
    /// Of each of the band's bones: whether it deforms her, and the inverse of its rest matrix.
    bones: Vec<Option<DMat4>>,
}

fn wide(m: &Matrix4) -> DMat4 {
    DMat4::from_cols_array_2d(&m.to_f64()).transpose()
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-12)
}

pub fn bands(ctx: &Ctx) -> Result<Vec<Band>> {
    let mut out = Vec::new();
    for (name, prop) in ctx.props.iter() {
        let Some((worn, strap)) = prop.worn.as_ref().and_then(|w| Some((w, w.strap.as_ref().filter(|s| s.sim)?))) else { continue };
        let m = ctx.cast.get(&worn.cast).ok_or_else(|| anyhow!("prop {}: no cast member {}", name.repr(), worn.cast.repr()))?;
        let bones = strap
            .bones
            .iter()
            .map(|b| Ok(bone(&ctx.sc, m.arm, b)?.use_deform.then_some(wide(&rest(&ctx.sc, m.arm, b)?).inverse())))
            .collect::<Result<_>>()?;
        out.push(Band { prop: name.to_owned(), strap: strap.clone(), at: worn.at, arm: m.arm, bones });
    }
    Ok(out)
}

impl Band {
    /// What the walk reads of it: the strap's object, her armature and the bones that carry it.
    pub fn ask(&self, req: &mut Request) {
        req.world(self.strap.object).world(self.arm).bones(self.arm, &self.strap.bones, true, false, false);
    }

    /// The solver's input, and the strap object's matrix on every frame.
    fn input(&self, got: &Sample, fps: f64) -> Result<(Input, Vec<DMat4>)> {
        let s = &self.strap;
        let n = s.path.len();
        let object: Vec<DMat4> = got.matrix_world(s.object)?.iter().map(wide).collect();
        let posed = got.bones(self.arm)?;
        let at = s.bones.iter().map(|b| posed.index(b)).collect::<Result<Vec<_>>>()?;
        let back = self.at.inverse();
        let own: Vec<(DVec3, DVec3)> =
            s.path.iter().zip(&s.normals).map(|(p, v)| (back.transform_point3(*p), back.transform_vector3(*v))).collect();
        // where her skin takes a point of her rest space
        let carried = |world: &DMat4, bones: &[DMat4], i: usize, p: DVec3| {
            let (mut sum, mut total) = (DVec3::ZERO, 0.0);
            for (k, m) in bones.iter().enumerate().filter(|(k, _)| self.bones[*k].is_some()) {
                let w = s.weights[i * s.bones.len() + k];
                if w > 0.0 {
                    sum += w * m.transform_point3(p);
                    total += w;
                }
            }
            world.transform_point3(if total > 0.0 { sum / total } else { p })
        };
        let rows: Vec<[Vec<[f64; 3]>; 5]> = got
            .matrix_world(self.arm)?
            .par_iter()
            .zip(&object)
            .enumerate()
            .map(|(f, (arm, w))| {
                let arm = wide(arm);
                let move_of = |(k, &c): (usize, &usize)| self.bones[k].map_or(DMat4::IDENTITY, |r| wide(&posed.frame(f)[c]) * r);
                let bones: Vec<DMat4> = at.iter().enumerate().map(move_of).collect();
                let mut out: [Vec<[f64; 3]>; 5] = std::array::from_fn(|_| Vec::with_capacity(n));
                for i in 0..n {
                    let on = carried(&arm, &bones, i, s.path[i]);
                    let off = carried(&arm, &bones, i, s.path[i] + 0.02 * s.normals[i]);
                    let under = s.under[i].map_or(DVec3::NAN, |u| carried(&arm, &bones, i, u));
                    let held = [w.transform_point3(own[i].0), unit(w.transform_vector3(own[i].1))];
                    for (o, v) in out.iter_mut().zip([held[0], held[1], on, unit(off - on), under]) {
                        o.push(v.to_array());
                    }
                }
                out
            })
            .collect();
        let mut columns: [Vec<[f64; 3]>; 5] = std::array::from_fn(|_| Vec::with_capacity(rows.len() * n));
        for r in rows {
            columns.iter_mut().zip(r).for_each(|(c, r)| c.extend(r));
        }
        let [held, held_n, carried, carried_n, under] = columns;
        let kind = |o: &On| match o {
            On::Prop => 0,
            On::Her => 1,
            On::Air => 2,
        };
        let input = Input {
            spec: Spec { fps, substeps: SUBSTEPS, slack: s.slack, standoff: s.standoff, settle_s: SETTLE_S },
            rest: s.path.iter().map(|p| p.to_array()).collect(),
            kind: s.on.iter().map(kind).collect(),
            held,
            carried,
            held_n,
            carried_n,
            under,
        };
        Ok((input, object))
    }
}

/// Solves the straps from the walk that read what carries them and hangs their point caches on them; the reports, and what
/// each solve was.
pub fn simulate(ctx: &mut Ctx, bands: &[Band], got: &Sample) -> Result<(Table, Vec<Value>)> {
    let code = mk_base::code!("../../../mkr-solve/src/strap.rs");
    let fps = ctx.fps;
    let ready = bands
        .iter()
        .map(|b| {
            let (i, world) = b.input(got, fps)?;
            let key = Key::new("strap", code).str(&format!("{:?}", i.spec)).pod(&i.rest).pod(&i.kind).pod(&i.held).pod(&i.held_n);
            let key = key.pod(&i.carried).pod(&i.carried_n).pod(&i.under).finish();
            Ok((Job { tag: format!("strap-{}", b.prop), key }, i, world))
        })
        .collect::<Result<Vec<_>>>()?;
    let (mut jobs, mut inputs, mut worlds) = (Vec::new(), Vec::new(), Vec::new());
    for (j, i, w) in ready {
        jobs.push(j);
        inputs.push(i);
        worlds.push(w);
    }
    let kept = ctx.solve_all("strap", &jobs, |todo, keep| {
        let solved: Vec<_> = todo.par_iter().map(|&i| mkr_solve::strap::simulate(&inputs[i])).collect();
        for (&i, s) in todo.iter().zip(solved) {
            let s = s.map_err(|e| anyhow!("{}: {e}", jobs[i].tag))?;
            let shape = vec![s.x.len() / s.points, s.points, 3];
            let arrays = [("x".to_owned(), table(shape.clone(), &s.x)), ("n".to_owned(), table(shape, &s.n))].into();
            keep.give(i, Solved { arrays, report: s.report.into() })?;
        }
        Ok(())
    })?;
    let side = match &ctx.out {
        Some(out) => ctx.path(out).with_extension("wear"),
        None => ctx.cache.path("strap", "", "").parent().map(Path::to_owned).unwrap_or_default(),
    };
    std::fs::create_dir_all(&side).with_context(|| side.display().to_string())?;
    let (mut said, mut solves) = (Table::new(), Vec::new());
    for ((b, k), world) in bands.iter().zip(&kept).zip(&worlds) {
        let o = b.strap.object;
        let name = ctx.sc.name(o).to_owned();
        let points = ctx.sc[ctx.sc.mesh_of(o)?].vertices;
        let file = side.join(format!("{name}.pc2"));
        play(ctx, b, k, world, points, &file)?;
        let text = file.display().to_string();
        let start = ctx.start as f64;
        ctx.sc.add_modifier(o, "frames", "MESH_CACHE", |m| {
            m.props.0.set("cache_format", "PC2");
            m.props.0.set("filepath", text.as_str());
            m.props.0.set("frame_start", start);
            m.file = Some(text.clone());
        })?;
        let mut report = k.solved.report.clone();
        report["cache"] = json!({"key": k.key, "hit": k.hit});
        ctx.log(format_args!("strap {} {report}", b.prop));
        said.insert(b.prop.clone(), report);
        solves.push(json!({"tag": format!("strap-{}", b.prop), "kind": "strap", "key": k.key, "hit": k.hit, "object": name}));
    }
    Ok((said, solves))
}

/// Puts the band's frames at `file`: those already there, when they were made of the same; else those kept in the cache,
/// made when it has none.
fn play(ctx: &Ctx, b: &Band, k: &Kept, world: &[DMat4], points: usize, file: &Path) -> Result<()> {
    let n = frames(ctx);
    let code = mk_base::code!("../../../mk-build/src/wear/strap.rs", "straps.rs");
    let matrices: Vec<[f64; 16]> = world.iter().map(DMat4::to_cols_array).collect();
    let key = Key::new("strap_frames", code).str(&k.key).pod(&[b.strap.width, b.strap.thick]).pod(&matrices).finish();
    let whole = |p: &Path| std::fs::metadata(p).is_ok_and(|m| m.len() == (32 + 12 * n * points) as u64);
    let note = file.with_extension("pc2.key");
    if std::fs::read_to_string(&note).is_ok_and(|kept| kept == key) && whole(file) {
        return Ok(());
    }
    let made = ctx.cache.path("strap_frames", &key, "pc2");
    if !whole(&made) {
        let (x, facing) = (super::rows::<3>(k, "x")?, super::rows::<3>(k, "n")?);
        let line = x.len() / n;
        let bands: Vec<Vec<[f32; 3]>> = (0..n)
            .into_par_iter()
            .map(|f| {
                let back = world[f].inverse();
                let own = |v: &[[f64; 3]], of: fn(&DMat4, DVec3) -> DVec3| -> Vec<DVec3> {
                    v[f * line..][..line].iter().map(|p| of(&back, DVec3::from_array(*p))).collect()
                };
                let mesh = band_mesh(&own(&x, DMat4::transform_point3), &own(&facing, DMat4::transform_vector3), b.strap.width, b.strap.thick);
                mesh.v.iter().map(|p| p.as_vec3().to_array()).collect()
            })
            .collect();
        let got = bands.first().map_or(0, Vec::len);
        ensure!(got == points, "prop {}: the strap's mesh has {points} points, its frames {got}", b.prop.repr());
        write_pc2(&made, &bands)?;
    }
    std::fs::remove_file(&note).ok();
    place(&made, file)?;
    std::fs::write(&note, key).with_context(|| note.display().to_string())
}

pub fn beside(file: &Path) -> PathBuf {
    file.with_extension(format!("{}.tmp", std::process::id()))
}

/// Frames of points as a PC2 point cache: what a Mesh Cache modifier plays, sample i on its start frame plus i.
pub fn write_pc2(file: &Path, frames: &[Vec<[f32; 3]>]) -> Result<()> {
    let points = frames.first().map_or(0, Vec::len);
    let mut out = Vec::with_capacity(32 + 12 * points * frames.len());
    out.extend_from_slice(b"POINTCACHE2\0");
    out.extend_from_slice(&1i32.to_le_bytes());
    out.extend_from_slice(&(points as i32).to_le_bytes());
    out.extend_from_slice(&0.0f32.to_le_bytes());
    out.extend_from_slice(&1.0f32.to_le_bytes());
    out.extend_from_slice(&(frames.len() as i32).to_le_bytes());
    frames.iter().for_each(|f| out.extend_from_slice(bytemuck::cast_slice(f)));
    let write = || {
        std::fs::create_dir_all(file.parent().unwrap_or(Path::new("")))?;
        std::fs::write(beside(file), &out)?;
        std::fs::rename(beside(file), file)
    };
    write().with_context(|| file.display().to_string())
}

/// `from` at `to`: a link to it (a copy where the file system links none) in place of what was there; what linked to the old
/// file keeps it.
pub fn place(from: &Path, to: &Path) -> Result<()> {
    let part = beside(to);
    std::fs::remove_file(&part).ok();
    std::fs::hard_link(from, &part)
        .or_else(|_| std::fs::copy(from, &part).map(drop))
        .and_then(|()| std::fs::rename(&part, to))
        .with_context(|| to.display().to_string())
}
