//! The model lab (`model/lab.py`): a character seen without a renderer. Views and pose sheets posed by the model's own
//! weights, several models side by side at one scale with their numbers, and a red line drawn on a sheet read back in
//! millimetres.
//!
//! Model space throughout: metres, Z up, -Y forward, +X her left. Numbers within 1e-5; the pictures are the Python's but
//! for their letters.

mod match_up;
mod measure;
mod render;
mod sheet;
mod trace;

pub use measure::{Cut, Loop, measure, sections};
pub use render::{BG, Camera, Frame, render, scene_colours};
pub use sheet::{Sheet, SheetOptions, sheet};
pub use trace::{cell_world, red_pixels, sheet_cell, trace, trace_points};

use crate::picture;
use crate::pmx_take::{texture_file, to_model};
use anyhow::{Context, Result, bail, ensure};
use glam::{DVec3, dvec3};
use mk_model::pmx::{self, Offsets};
pub use mk_model_core::pose::POSES;
use mk_model_core::pose::{Rig, Rigid, Skin, Turns};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

/// What can be framed and measured; the hand, the foot, the arm and the leg are of one side.
pub const REGIONS: [&str; 6] = ["body", "head", "hand", "foot", "arm", "leg"];
pub const SIDED: [&str; 4] = ["hand", "foot", "arm", "leg"];

/// The views a sheet of a region shows when none are named.
pub fn views(region: &str) -> [&'static str; 4] {
    match region {
        "head" => ["front", "3q", "outer", "back"],
        "hand" => ["back", "palm", "thumb", "3q"],
        "foot" => ["outer", "top", "front", "sole"],
        _ => ["front", "outer", "back", "3q"],
    }
}

/// A vertex morph with the groups that use it unrolled: each vertex and how far it moves.
#[derive(Clone, Debug)]
pub struct Shape {
    pub name: String,
    /// The PMX's: 1 eyebrow, 2 eye, 3 mouth, 4 other.
    pub panel: u8,
    pub moves: Vec<(u32, DVec3)>,
}

/// A model as the lab uses it.
#[derive(Clone, Debug)]
pub struct Model {
    pub label: String,
    pub source: String,
    /// The PMX's name, Japanese and English.
    pub names: [String; 2],
    pub verts: Vec<DVec3>,
    pub normals: Vec<DVec3>,
    /// u right and v down, as PMX and glTF have it.
    pub uv: Vec<[f32; 2]>,
    /// Clockwise seen from the front.
    pub tris: Vec<[u32; 3]>,
    pub tri_mat: Vec<u32>,
    pub mat_names: Vec<String>,
    /// Each material's colour in the light, 0..255: its diffuse times its texture's mean.
    pub lit: Vec<DVec3>,
    pub rgba: Vec<[f64; 4]>,
    pub textures: Vec<Option<PathBuf>>,
    pub double_sided: Vec<bool>,
    /// Materials that are not drawn (diffuse alpha about 0).
    pub hidden: Vec<bool>,
    pub bones: Vec<String>,
    pub rig: Rig,
    pub skin: Skin,
    pub morphs: Vec<Shape>,
}

/// The mean colour of a picture's texels that are more seen than not (of all, when none is), 0..1.
fn mean_texture(path: &Path) -> Result<DVec3> {
    let px = picture::resize_rgba(&picture::open(path)?.into_rgba8(), [64, 64], picture::Filter::Bilinear);
    let mean = |of: &dyn Fn(&&[u8; 4]) -> bool| {
        let (n, sum) = px.iter().filter(of).fold((0, DVec3::ZERO), |(n, s), p| (n + 1, s + dvec3(p[0].into(), p[1].into(), p[2].into())));
        (n > 0).then(|| sum / 255.0 / f64::from(n))
    };
    Ok(mean(&|p| p[3] > 127).or_else(|| mean(&|_| true)).unwrap_or(DVec3::ONE))
}

/// The model in a PMX file; `unit` metres a PMX unit, `label` the file's name when there is none.
pub fn load(path: &Path, label: Option<&str>, unit: f64) -> Result<Model> {
    let path = mk_base::config::expand(path);
    ensure!(path.is_file(), "{} does not exist", path.display());
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let root = path.parent().unwrap_or(Path::new(""));
    from_pmx(&mk_model::read(&path)?, root, unit, label.unwrap_or(&stem), &path.display().to_string())
}

/// A PMX in memory (one just assembled, say); its texture paths are taken against `root`.
pub fn from_pmx(m: &pmx::Model, root: &Path, unit: f64, label: &str, source: &str) -> Result<Model> {
    let mut out = plain(m, root, unit, label, source);
    let mut found: Vec<&PathBuf> = out.textures.iter().flatten().collect();
    found.sort();
    found.dedup();
    let means: Vec<DVec3> = found.par_iter().map(|p| mean_texture(p)).collect::<Result<_>>()?;
    for (lit, t) in out.lit.iter_mut().zip(&out.textures) {
        let mean = t.as_ref().and_then(|p| found.binary_search(&p).ok()).map_or(DVec3::ONE, |i| means[i]);
        *lit = (*lit / 255.0 * mean).clamp(DVec3::ZERO, DVec3::ONE) * 255.0;
    }
    Ok(out)
}

/// The model with its materials' diffuse as their colours, no texture opened.
pub(crate) fn plain(m: &pmx::Model, root: &Path, unit: f64, label: &str, source: &str) -> Model {
    let v = &m.vertices;
    let nb = m.bones.len() as i32;
    let bone = |i: i32| (0..nb).contains(&i).then_some(i as usize);
    let textures: Vec<_> = m.materials.iter().map(|m2| texture_file(m, root, m2.texture)).collect();
    let colour = |m: &pmx::Material| {
        let [r, g, b, _] = m.diffuse.map(f64::from);
        dvec3(r, g, b) * 255.0
    };
    let heads: Vec<DVec3> = m.bones.iter().map(|b| to_model(b.pos) * unit).collect();
    let tails = m.bones.iter().zip(&heads).map(|(b, &h)| match b.tail {
        pmx::Tail::Offset(t) => h + to_model(t) * unit,
        pmx::Tail::Bone(t) => bone(t).map_or(h, |t| heads[t]),
    });
    let grants = m.bones.iter().map(|b| {
        let g = b.grant.filter(|g| g.rotate)?;
        Some((bone(g.parent)?, f64::from(g.ratio)))
    });
    let bones: Vec<String> = m.bones.iter().map(|b| b.name.clone()).collect();
    let rig = Rig::of(&bones, heads.clone(), tails.collect(), m.bones.iter().map(|b| bone(b.parent)).collect(), grants.collect());
    let skin = Skin {
        bones: v.bones.iter().zip(&v.weights).map(|(b, w)| std::array::from_fn(|k| if b[k] >= 0 && w[k] > 0.0 { b[k] as u32 } else { 0 })).collect(),
        weights: v
            .bones
            .iter()
            .zip(&v.weights)
            .map(|(b, w)| {
                let w: [f64; 4] = std::array::from_fn(|k| if b[k] >= 0 && w[k] > 0.0 { w[k].into() } else { 0.0 });
                let sum: f64 = w.iter().sum();
                w.map(|w| if sum > 0.0 { w / sum.max(1e-12) } else { 0.0 })
            })
            .collect(),
    };
    let mut morphs: Vec<Shape> = Vec::new();
    for (i, s) in m.morphs.iter().enumerate() {
        let mut moves = Vec::new();
        let mut stack = vec![(i, 1.0, vec![i])];
        while let Some((j, w, seen)) = stack.pop() {
            match &m.morphs[j].offsets {
                Offsets::Vertex(o) => moves.extend(o.iter().map(|&(v, d)| (v, w * (to_model(d) * unit)))),
                Offsets::Group(o) => {
                    for &(k, r) in o {
                        if let Some(k) = usize::try_from(k).ok().filter(|k| *k < m.morphs.len() && !seen.contains(k)) {
                            stack.push((k, w * f64::from(r), [&seen[..], &[k]].concat()));
                        }
                    }
                }
                _ => {}
            }
        }
        if !moves.is_empty() {
            let shape = Shape { name: s.name.clone(), panel: s.panel, moves };
            match morphs.iter_mut().find(|m| m.name == s.name) {
                Some(m) => *m = shape,
                None => morphs.push(shape),
            }
        }
    }
    Model {
        label: label.to_owned(),
        source: source.to_owned(),
        names: [m.name.clone(), m.name_en.clone()],
        verts: v.pos.iter().map(|p| to_model(*p) * unit).collect(),
        normals: v.normal.iter().map(|n| to_model(*n)).map(|n| n / n.length().max(1e-12)).collect(),
        uv: v.uv.clone(),
        tris: m.faces.as_chunks::<3>().0.to_vec(),
        tri_mat: m.materials.iter().zip(0..).flat_map(|(m, i)| std::iter::repeat_n(i, m.index_count / 3)).collect(),
        mat_names: m.materials.iter().map(|m| m.name.clone()).collect(),
        lit: m.materials.iter().map(colour).collect(),
        rgba: m.materials.iter().map(|m| m.diffuse.map(f64::from)).collect(),
        double_sided: m.materials.iter().map(|m| m.double_sided).collect(),
        hidden: m.materials.iter().map(|m| f64::from(m.diffuse[3]) < 0.05).collect(),
        textures,
        bones,
        rig,
        skin,
        morphs,
    }
}

impl Model {
    /// The bone of a semantic name (`wrist.L`).
    pub fn sem(&self, name: &str) -> Option<usize> {
        self.rig.sem(name)
    }

    pub fn head(&self, name: &str) -> Result<DVec3> {
        self.sem(name).map(|b| self.rig.heads[b]).with_context(|| format!("{}: no {name} bone", self.label))
    }

    /// The vertices a drawn material uses.
    pub fn visible(&self) -> Vec<bool> {
        let mut out = vec![false; self.verts.len()];
        let drawn = self.tris.iter().zip(&self.tri_mat).filter(|(_, m)| !self.hidden[**m as usize]);
        drawn.flat_map(|(t, _)| t).for_each(|&v| out[v as usize] = true);
        out
    }

    /// The bone with the largest weight on each vertex.
    pub fn dominant(&self) -> Vec<u32> {
        let heaviest = |w: &[f64; 4]| (1..4).fold(0, |best, i| if w[i] > w[best] { i } else { best });
        self.skin.bones.iter().zip(&self.skin.weights).map(|(b, w)| b[heaviest(w)]).collect()
    }

    /// Positions and normals after the morphs and the pose: one of [`POSES`], or the name of a morph.
    pub fn deform(&self, pose: Option<&str>, morphs: &[(&str, f64)]) -> Result<(Vec<DVec3>, Vec<DVec3>)> {
        let mut verts = self.verts.clone();
        let mut morphs = morphs.to_vec();
        let mut pose = pose.unwrap_or("rest");
        if !POSES.contains(&pose) {
            if !self.morphs.iter().any(|m| m.name == pose) {
                bail!("{}: no pose or morph '{pose}'; poses: {}", self.label, POSES.join(", "));
            }
            morphs.push((std::mem::replace(&mut pose, "rest"), 1.0));
        }
        for (name, w) in morphs {
            let m = self.morphs.iter().find(|m| m.name == name).with_context(|| format!("{}: no morph '{name}'", self.label))?;
            m.moves.iter().for_each(|&(v, d)| verts[v as usize] += w * d);
        }
        if ["relaxed", "curled", "fist", "spread"].contains(&pose) {
            for side in ['L', 'R'].into_iter().filter(|s| self.rig.bone("wrist", *s).is_some()) {
                hand_axes(self, side)?; // says which bone is missing
            }
        }
        let turns = self.rig.pose(pose).with_context(|| self.label.clone())?;
        if turns.is_empty() {
            return Ok((verts, self.normals.clone()));
        }
        Ok(self.skin.apply(&verts, &self.normals, &self.rig.matrices(&turns)))
    }

    /// Every bone's transform for local rotations.
    pub fn matrices(&self, turns: &Turns) -> Vec<Rigid> {
        self.rig.matrices(turns)
    }
}

fn unit(v: DVec3) -> DVec3 {
    v / v.length().max(1e-12)
}

/// Along the hand, across it towards the little finger, out of the palm.
fn hand_axes(m: &Model, side: char) -> Result<[DVec3; 3]> {
    for n in ["wrist", "middle1", "index1", "little1"] {
        m.head(&format!("{n}.{side}"))?;
    }
    m.rig.hold(side).map(|h| [h.along, h.across, h.out]).context("no hand")
}

/// The drawn vertices of a region: those that hang most on its bone, or on what hangs on it.
pub fn region_mask(m: &Model, region: &str, side: char) -> Result<Vec<bool>> {
    let root = match region {
        "body" => return Ok(m.visible()),
        "head" => "head".to_owned(),
        "hand" => format!("wrist.{side}"),
        "foot" => format!("ankle.{side}"),
        "arm" | "leg" => format!("{region}.{side}"),
        _ => bail!("no region '{region}'; regions: {}", REGIONS.join(", ")),
    };
    let b = m.sem(&root).with_context(|| format!("{}: no {root} bone for the {region} region", m.label))?;
    let under = m.rig.subtree(b);
    Ok(m.visible().into_iter().zip(m.dominant()).map(|(v, d)| v && under[d as usize]).collect())
}

/// A view's name, the way towards its camera, and up.
pub type ViewDir = (&'static str, DVec3, DVec3);

/// The views of a region; `outer` and `inner` are the outside and the inside of her side.
pub fn view_dirs(m: &Model, region: &str, side: char) -> Result<Vec<ViewDir>> {
    let s = if side == 'L' { 1.0 } else { -1.0 };
    let (x, y, z) = (DVec3::X, DVec3::Y, DVec3::Z);
    if region == "hand" {
        let [a, r, n] = hand_axes(m, side)?;
        return Ok(vec![("back", -n, a), ("palm", n, a), ("thumb", -r, a), ("little", r, a), ("3q", unit(-n - r), a), ("tip", a, -n)]);
    }
    Ok(vec![
        ("front", -y, z), ("back", y, z), ("outer", s * x, z), ("inner", -s * x, z), ("3q", unit(dvec3(0.71 * s, -0.71, 0.0)), z),
        ("top", z, y), ("sole", -z, -y),
    ])
}

/// A view's name on a sheet.
pub fn view_label(view: &str, side: char) -> &str {
    match view {
        "outer" | "inner" if (view == "outer") == (side == 'L') => "left side",
        "outer" | "inner" => "right side",
        _ => view,
    }
}

/// Where a region is measured from, and along what: the hand towards its fingers, a limb from its root, the foot forwards,
/// the body and the head upwards.
pub fn region_axis(m: &Model, region: &str, side: char) -> Result<(DVec3, DVec3)> {
    let head = |n: &str| m.head(&format!("{n}.{side}"));
    Ok(match region {
        "hand" => (head("wrist")?, hand_axes(m, side)?[0]),
        "arm" => (head("arm")?, unit(head("wrist")? - head("arm")?)),
        "leg" => (head("leg")?, unit(head("ankle")? - head("leg")?)),
        "foot" => (head("ankle")?, -DVec3::Y),
        "head" => (m.head("head")?, DVec3::Z),
        _ => (DVec3::ZERO, DVec3::Z),
    })
}
