//! Blender's own evaluation of a scene, dumped frame by frame (`mkmmd/blender/truth_dump.py`; the format is in
//! docs/native_build.md, "The truth dump"): read here and compared with ours.
//!
//! `Truth::read` reads every array whole into memory (the bench's whole dump is about 1.2 GB; a dump of a frame
//! range is what most comparisons want). Values come out as `f32` slices by name and frame index; matrices are 16
//! numbers row-major. A `Comparison` gathers the differences of our values with the dump's, frame by frame, and
//! makes a `Report` (largest difference, where, and the worst N).

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

/// The six camera values a dump holds per frame, in their order.
pub const CAMERA_FIELDS: [&str; 6] = ["lens", "shift_x", "shift_y", "sensor_width", "clip_start", "clip_end"];

#[derive(Deserialize)]
struct FileRef {
    file: String,
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct ObjectsDoc {
    names: Vec<String>,
    matrix_world: FileRef,
    hide_render: FileRef,
}

#[derive(Deserialize)]
struct ArmatureDoc {
    name: String,
    bones: Vec<String>,
    #[serde(flatten)]
    data: FileRef,
}

#[derive(Deserialize)]
struct KeyDoc {
    name: String,
    user: String,
    blocks: Vec<String>,
    #[serde(flatten)]
    data: FileRef,
}

#[derive(Deserialize)]
struct NamedDoc {
    name: String,
    #[serde(flatten)]
    data: FileRef,
}

#[derive(Deserialize)]
struct InfluenceEntry {
    owner: String,
    bone: Option<String>,
    constraint: String,
}

#[derive(Deserialize)]
struct InfluencesDoc {
    entries: Vec<InfluenceEntry>,
    #[serde(flatten)]
    data: FileRef,
}

#[derive(Deserialize)]
struct Doc {
    version: u32,
    frames: FileRef,
    objects: ObjectsDoc,
    armatures: Vec<ArmatureDoc>,
    shape_keys: Vec<KeyDoc>,
    cameras: Vec<NamedDoc>,
    curves: Vec<NamedDoc>,
    influences: InfluencesDoc,
}

/// One float32 file of a dump: its shape (frames first) and its values.
#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl Array {
    fn read(dir: &Path, r: &FileRef, frames: usize) -> Result<Array> {
        let path = dir.join(&r.file);
        if r.shape.first() != Some(&frames) {
            bail!("{}: shape {:?} does not start with the {frames} frames", path.display(), r.shape);
        }
        let n: usize = r.shape.iter().product();
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        if bytes.len() != n * 4 {
            bail!("{}: {} bytes, shape {:?} wants {}", path.display(), bytes.len(), r.shape, n * 4);
        }
        let data = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Array { shape: r.shape.clone(), data })
    }

    /// The values of one frame (everything after the frame axis).
    pub fn frame(&self, f: usize) -> &[f32] {
        let n = self.stride();
        &self.data[f * n..(f + 1) * n]
    }

    /// The values of one frame and one item of the second axis.
    pub fn item(&self, f: usize, i: usize) -> &[f32] {
        let n: usize = self.shape[2..].iter().product();
        &self.frame(f)[i * n..(i + 1) * n]
    }

    fn stride(&self) -> usize {
        self.shape[1..].iter().product()
    }
}

/// An armature's bones and their `pose_bone.matrix` `[F, B, 16]`.
#[derive(Debug, Clone)]
pub struct Armature {
    pub name: String,
    pub bones: Vec<String>,
    pub matrices: Array,
    index: HashMap<String, usize>,
}

/// A shape-key datablock (`user`: the mesh or curve that has it) and its blocks' values `[F, K]`.
#[derive(Debug, Clone)]
pub struct ShapeKey {
    pub name: String,
    pub user: String,
    pub blocks: Vec<String>,
    pub values: Array,
}

/// A constraint whose influence is animated: its object, its bone (None for an object constraint), its name.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct InfluenceKey {
    pub owner: String,
    pub bone: Option<String>,
    pub constraint: String,
}

/// A whole dump.
#[derive(Debug, Clone)]
pub struct Truth {
    pub frames: Vec<f64>,
    pub objects: Vec<String>,
    pub matrix_world: Array,
    pub hide_render: Array,
    pub armatures: Vec<Armature>,
    pub shape_keys: Vec<ShapeKey>,
    /// Camera object name and `[F, 6]` (`CAMERA_FIELDS`).
    pub cameras: Vec<(String, Array)>,
    /// Curve object name and its evaluated control points `[F, P, 4]`.
    pub curves: Vec<(String, Array)>,
    pub influence_keys: Vec<InfluenceKey>,
    pub influences: Array,
    objects_index: HashMap<String, usize>,
}

impl Truth {
    /// Reads a dump folder whole into memory.
    pub fn read(dir: impl AsRef<Path>) -> Result<Truth> {
        let dir = dir.as_ref();
        let json = dir.join("truth.json");
        let doc: Doc = serde_json::from_slice(&std::fs::read(&json).with_context(|| format!("reading {}", json.display()))?)
            .with_context(|| format!("parsing {}", json.display()))?;
        if doc.version != 1 {
            bail!("{}: version {} is not implemented", json.display(), doc.version);
        }
        let nf = *doc.frames.shape.first().ok_or_else(|| anyhow!("frames without a shape"))?;
        let frames = Array::read(dir, &doc.frames, nf)?.data.iter().map(|&f| f as f64).collect();
        let check = |a: &Array, tail: &[usize], what: &str| -> Result<()> {
            if a.shape[1..] != *tail {
                bail!("{what}: shape {:?}, expected [F, {tail:?}]", a.shape);
            }
            Ok(())
        };
        let n = doc.objects.names.len();
        let matrix_world = Array::read(dir, &doc.objects.matrix_world, nf)?;
        check(&matrix_world, &[n, 16], "matrix_world")?;
        let hide_render = Array::read(dir, &doc.objects.hide_render, nf)?;
        check(&hide_render, &[n], "hide_render")?;
        let armatures = doc
            .armatures
            .into_iter()
            .map(|a| {
                let matrices = Array::read(dir, &a.data, nf)?;
                check(&matrices, &[a.bones.len(), 16], &a.name)?;
                let index = a.bones.iter().enumerate().map(|(i, b)| (b.clone(), i)).collect();
                Ok(Armature { name: a.name, bones: a.bones, matrices, index })
            })
            .collect::<Result<_>>()?;
        let shape_keys = doc
            .shape_keys
            .into_iter()
            .map(|k| {
                let values = Array::read(dir, &k.data, nf)?;
                check(&values, &[k.blocks.len()], &k.name)?;
                Ok(ShapeKey { name: k.name, user: k.user, blocks: k.blocks, values })
            })
            .collect::<Result<_>>()?;
        let cameras = doc
            .cameras
            .into_iter()
            .map(|c| {
                let a = Array::read(dir, &c.data, nf)?;
                check(&a, &[6], &c.name)?;
                Ok((c.name, a))
            })
            .collect::<Result<_>>()?;
        let curves = doc
            .curves
            .into_iter()
            .map(|c| {
                let a = Array::read(dir, &c.data, nf)?;
                if a.shape.len() != 3 || a.shape[2] != 4 {
                    bail!("{}: shape {:?}, expected [F, P, 4]", c.name, a.shape);
                }
                Ok((c.name, a))
            })
            .collect::<Result<_>>()?;
        let influence_keys: Vec<InfluenceKey> = doc
            .influences
            .entries
            .into_iter()
            .map(|e| InfluenceKey { owner: e.owner, bone: e.bone, constraint: e.constraint })
            .collect();
        let influences = Array::read(dir, &doc.influences.data, nf)?;
        check(&influences, &[influence_keys.len()], "influences")?;
        let objects_index = doc.objects.names.iter().enumerate().map(|(i, o)| (o.clone(), i)).collect();
        Ok(Truth {
            frames,
            objects: doc.objects.names,
            matrix_world,
            hide_render,
            armatures,
            shape_keys,
            cameras,
            curves,
            influence_keys,
            influences,
            objects_index,
        })
    }

    /// The index of a frame number in the dump.
    pub fn frame_index(&self, frame: f64) -> Option<usize> {
        self.frames.iter().position(|&f| f == frame)
    }

    pub fn armature(&self, name: &str) -> Option<&Armature> {
        self.armatures.iter().find(|a| a.name == name)
    }

    /// A bone's `pose_bone.matrix` (armature space, row-major) on frame index `f`.
    pub fn bone_matrix(&self, armature: &str, bone: &str, f: usize) -> Option<&[f32]> {
        let a = self.armature(armature)?;
        Some(a.matrices.item(f, *a.index.get(bone)?))
    }

    /// Every bone of an armature on frame index `f`: `[B * 16]`, bones in `Armature::bones` order.
    pub fn bone_matrices(&self, armature: &str, f: usize) -> Option<&[f32]> {
        Some(self.armature(armature)?.matrices.frame(f))
    }

    pub fn object_index(&self, name: &str) -> Option<usize> {
        self.objects_index.get(name).copied()
    }

    /// An object's `matrix_world` (row-major) on frame index `f`.
    pub fn matrix_world(&self, object: &str, f: usize) -> Option<&[f32]> {
        Some(self.matrix_world.item(f, self.object_index(object)?))
    }

    pub fn hide_render(&self, object: &str, f: usize) -> Option<bool> {
        Some(self.hide_render.frame(f)[self.object_index(object)?] != 0.0)
    }

    pub fn shape_key(&self, name: &str) -> Option<&ShapeKey> {
        self.shape_keys.iter().find(|k| k.name == name)
    }

    /// A key block's value (by key datablock and block name) on frame index `f`.
    pub fn key_value(&self, key: &str, block: &str, f: usize) -> Option<f32> {
        let k = self.shape_key(key)?;
        Some(k.values.frame(f)[k.blocks.iter().position(|b| b == block)?])
    }

    /// A camera's `CAMERA_FIELDS` on frame index `f`.
    pub fn camera(&self, object: &str, f: usize) -> Option<&[f32]> {
        Some(self.cameras.iter().find(|c| c.0 == object)?.1.frame(f))
    }

    /// A curve's evaluated control points `[P * 4]` on frame index `f`.
    pub fn curve_points(&self, object: &str, f: usize) -> Option<&[f32]> {
        Some(self.curves.iter().find(|c| c.0 == object)?.1.frame(f))
    }

    /// An animated constraint influence on frame index `f`; `bone` None for an object constraint.
    pub fn influence(&self, owner: &str, bone: Option<&str>, constraint: &str, f: usize) -> Option<f32> {
        let i = self
            .influence_keys
            .iter()
            .position(|k| k.owner == owner && k.bone.as_deref() == bone && k.constraint == constraint)?;
        Some(self.influences.frame(f)[i])
    }

    /// Every value of `other` against this dump's on the frames both hold. The two must hold the same names in the
    /// same order (two dumps of one scene): anything else is an `Err` naming it.
    pub fn compare(&self, other: &Truth, worst: usize) -> Result<Report> {
        let mut c = Comparison::new(worst);
        if self.objects != other.objects {
            bail!("the two dumps' objects differ");
        }
        for (fo, &frame) in other.frames.iter().enumerate() {
            let Some(f) = self.frame_index(frame) else { continue };
            c.frames += 1;
            for (i, name) in self.objects.iter().enumerate() {
                c.diff(Kind::MatrixWorld, name, frame, self.matrix_world.item(f, i), other.matrix_world.item(fo, i));
                c.diff(Kind::HideRender, name, frame, &self.hide_render.frame(f)[i..i + 1], &other.hide_render.frame(fo)[i..i + 1]);
            }
            for (a, b) in pairs(&self.armatures, &other.armatures, |a| &a.name, "armature")? {
                if a.bones != b.bones {
                    bail!("armature {}: the two dumps' bones differ", a.name);
                }
                for (i, bone) in a.bones.iter().enumerate() {
                    let name = format!("{}/{}", a.name, bone);
                    c.diff(Kind::Bone, &name, frame, a.matrices.item(f, i), b.matrices.item(fo, i));
                }
            }
            for (a, b) in pairs(&self.shape_keys, &other.shape_keys, |k| &k.name, "shape key")? {
                if a.blocks != b.blocks {
                    bail!("shape key {}: the two dumps' blocks differ", a.name);
                }
                for (i, block) in a.blocks.iter().enumerate() {
                    let name = format!("{}/{}", a.name, block);
                    c.diff(Kind::ShapeKey, &name, frame, &a.values.frame(f)[i..i + 1], &b.values.frame(fo)[i..i + 1]);
                }
            }
            for (a, b) in pairs(&self.cameras, &other.cameras, |c| &c.0, "camera")? {
                c.diff(Kind::Camera, &a.0, frame, a.1.frame(f), b.1.frame(fo));
            }
            for (a, b) in pairs(&self.curves, &other.curves, |c| &c.0, "curve")? {
                if a.1.shape[1..] != b.1.shape[1..] {
                    bail!("curve {}: the two dumps' point counts differ", a.0);
                }
                c.diff(Kind::CurvePoints, &a.0, frame, a.1.frame(f), b.1.frame(fo));
            }
            if self.influence_keys != other.influence_keys {
                bail!("the two dumps' animated influences differ");
            }
            for (i, k) in self.influence_keys.iter().enumerate() {
                c.diff(Kind::Influence, &k.label(), frame, &self.influences.frame(f)[i..i + 1], &other.influences.frame(fo)[i..i + 1]);
            }
        }
        Ok(c.report())
    }
}

impl InfluenceKey {
    /// `owner/bone/constraint` (`owner//constraint` for an object constraint).
    pub fn label(&self) -> String {
        format!("{}/{}/{}", self.owner, self.bone.as_deref().unwrap_or(""), self.constraint)
    }
}

fn pairs<'a, T>(a: &'a [T], b: &'a [T], name: impl Fn(&T) -> &String, what: &str) -> Result<Vec<(&'a T, &'a T)>> {
    if a.len() != b.len() || a.iter().zip(b).any(|(x, y)| name(x) != name(y)) {
        bail!("the two dumps' {what}s differ");
    }
    Ok(a.iter().zip(b).collect())
}

/// What a compared value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Bone,
    MatrixWorld,
    HideRender,
    ShapeKey,
    Camera,
    CurvePoints,
    Influence,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(match self {
            Kind::Bone => "bone",
            Kind::MatrixWorld => "matrix_world",
            Kind::HideRender => "hide_render",
            Kind::ShapeKey => "shape key",
            Kind::Camera => "camera",
            Kind::CurvePoints => "curve points",
            Kind::Influence => "influence",
        })
    }
}

/// One difference: what (kind and name: `armature/bone`, an object, `key/block`, a camera, a curve,
/// `owner/bone/constraint`), on which frame, at which component of the value, ours and Blender's.
#[derive(Debug, Clone, PartialEq)]
pub struct Diff {
    pub kind: Kind,
    pub name: String,
    pub frame: f64,
    pub component: usize,
    pub ours: f64,
    pub truth: f64,
    pub diff: f64,
}

impl fmt::Display for Diff {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "{:.3e} {} {:?} frame {} [{}]: ours {} Blender {}",
            self.diff, self.kind, self.name, self.frame, self.component, self.ours, self.truth
        )
    }
}

/// Gathers our values against a dump's, keeping the worst difference of each value (per kind, name and frame).
pub struct Comparison {
    worst_n: usize,
    worst: Vec<Diff>,
    pub values: usize,
    pub frames: usize,
    max_by_kind: HashMap<Kind, f64>,
}

impl Comparison {
    /// `worst`: how many of the largest differences the report lists.
    pub fn new(worst: usize) -> Comparison {
        Comparison { worst_n: worst, worst: Vec::new(), values: 0, frames: 0, max_by_kind: HashMap::new() }
    }

    /// Our values of one thing on one frame against the dump's (same length; a matrix row-major). A NaN on either
    /// side counts as an infinite difference.
    pub fn diff<T: Copy + Into<f64>>(&mut self, kind: Kind, name: &str, frame: f64, ours: &[T], truth: &[f32]) {
        assert_eq!(ours.len(), truth.len(), "{kind} {name:?} frame {frame}: {} values against {}", ours.len(), truth.len());
        self.values += 1;
        let mut best: Option<(usize, f64)> = None;
        for (i, (&o, &t)) in ours.iter().zip(truth).enumerate() {
            let (o, t) = (o.into(), t as f64);
            let d = if o.is_nan() || t.is_nan() { if o.is_nan() && t.is_nan() { 0.0 } else { f64::INFINITY } } else { (o - t).abs() };
            if best.map_or(true, |b| d > b.1) {
                best = Some((i, d));
            }
        }
        let Some((i, d)) = best else { return };
        let m = self.max_by_kind.entry(kind).or_insert(0.0);
        *m = m.max(d);
        if self.worst_n == 0 || d == 0.0 {
            return;
        }
        if self.worst.len() == self.worst_n && self.worst.last().is_some_and(|w| w.diff >= d) {
            return;
        }
        let diff = Diff { kind, name: name.to_owned(), frame, component: i, ours: ours[i].into(), truth: truth[i] as f64, diff: d };
        let at = self.worst.partition_point(|w| w.diff >= d);
        self.worst.insert(at, diff);
        self.worst.truncate(self.worst_n);
    }

    /// Our bone matrices of one armature on frame index `f` (row-major, bones in the dump's order) against the dump.
    pub fn bones(&mut self, truth: &Truth, armature: &str, f: usize, ours: &[[f64; 16]]) -> Result<()> {
        let a = truth.armature(armature).ok_or_else(|| anyhow!("the dump has no armature {armature:?}"))?;
        if ours.len() != a.bones.len() {
            bail!("armature {armature:?}: {} bones against the dump's {}", ours.len(), a.bones.len());
        }
        let frame = truth.frames[f];
        for (i, (m, bone)) in ours.iter().zip(&a.bones).enumerate() {
            self.diff(Kind::Bone, &format!("{armature}/{bone}"), frame, m, a.matrices.item(f, i));
        }
        Ok(())
    }

    /// One object's `matrix_world` (row-major) on frame index `f` against the dump.
    pub fn matrix_world(&mut self, truth: &Truth, object: &str, f: usize, ours: &[f64; 16]) -> Result<()> {
        let t = truth.matrix_world(object, f).ok_or_else(|| anyhow!("the dump has no object {object:?}"))?;
        self.diff(Kind::MatrixWorld, object, truth.frames[f], ours, t);
        Ok(())
    }

    pub fn hide_render(&mut self, truth: &Truth, object: &str, f: usize, ours: bool) -> Result<()> {
        let i = truth.object_index(object).ok_or_else(|| anyhow!("the dump has no object {object:?}"))?;
        self.diff(Kind::HideRender, object, truth.frames[f], &[ours as u8 as f64], &truth.hide_render.frame(f)[i..i + 1]);
        Ok(())
    }

    /// A shape-key datablock's block values on frame index `f`, in the dump's block order.
    pub fn shape_key(&mut self, truth: &Truth, key: &str, f: usize, ours: &[f64]) -> Result<()> {
        let k = truth.shape_key(key).ok_or_else(|| anyhow!("the dump has no shape key {key:?}"))?;
        if ours.len() != k.blocks.len() {
            bail!("shape key {key:?}: {} values against the dump's {}", ours.len(), k.blocks.len());
        }
        for (i, (v, block)) in ours.iter().zip(&k.blocks).enumerate() {
            self.diff(Kind::ShapeKey, &format!("{key}/{block}"), truth.frames[f], &[*v], &k.values.frame(f)[i..i + 1]);
        }
        Ok(())
    }

    /// A camera's `CAMERA_FIELDS` on frame index `f`.
    pub fn camera(&mut self, truth: &Truth, object: &str, f: usize, ours: &[f64; 6]) -> Result<()> {
        let t = truth.camera(object, f).ok_or_else(|| anyhow!("the dump has no camera {object:?}"))?;
        self.diff(Kind::Camera, object, truth.frames[f], ours, t);
        Ok(())
    }

    /// A curve's evaluated control points `(x, y, z, w)` on frame index `f`.
    pub fn curve_points(&mut self, truth: &Truth, object: &str, f: usize, ours: &[[f64; 4]]) -> Result<()> {
        let t = truth.curve_points(object, f).ok_or_else(|| anyhow!("the dump has no curve {object:?}"))?;
        if ours.len() * 4 != t.len() {
            bail!("curve {object:?}: {} points against the dump's {}", ours.len(), t.len() / 4);
        }
        self.diff(Kind::CurvePoints, object, truth.frames[f], ours.as_flattened(), t);
        Ok(())
    }

    /// An animated constraint influence on frame index `f`.
    pub fn influence(&mut self, truth: &Truth, owner: &str, bone: Option<&str>, constraint: &str, f: usize, ours: f64) -> Result<()> {
        let t = truth
            .influence(owner, bone, constraint, f)
            .ok_or_else(|| anyhow!("the dump has no animated influence {owner}/{}/{constraint}", bone.unwrap_or("")))?;
        let key = InfluenceKey { owner: owner.into(), bone: bone.map(Into::into), constraint: constraint.into() };
        self.diff(Kind::Influence, &key.label(), truth.frames[f], &[ours], &[t]);
        Ok(())
    }

    pub fn report(self) -> Report {
        let mut max_by_kind: Vec<(Kind, f64)> = self.max_by_kind.into_iter().collect();
        max_by_kind.sort_by(|a, b| b.1.total_cmp(&a.1).then((a.0 as u8).cmp(&(b.0 as u8))));
        Report { values: self.values, frames: self.frames, max_by_kind, worst: self.worst }
    }
}

/// What a comparison found: how many values (a matrix is one value) it compared, the largest difference of each
/// kind, and the worst differences, largest first.
#[derive(Debug, Clone)]
pub struct Report {
    pub values: usize,
    /// Frames compared (counted by `Truth::compare`; 0 when the comparison was fed by hand).
    pub frames: usize,
    pub max_by_kind: Vec<(Kind, f64)>,
    pub worst: Vec<Diff>,
}

impl Report {
    /// The largest difference (0 when everything agrees exactly).
    pub fn max(&self) -> f64 {
        self.max_by_kind.first().map_or(0.0, |m| m.1)
    }

    /// The worst difference, if any differs.
    pub fn worst(&self) -> Option<&Diff> {
        self.worst.first()
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        writeln!(f, "{} values compared ({} frames); largest difference {:.3e}", self.values, self.frames, self.max())?;
        for (k, m) in &self.max_by_kind {
            writeln!(f, "  {k}: {m:.3e}")?;
        }
        for d in &self.worst {
            writeln!(f, "  {d}")?;
        }
        Ok(())
    }
}
