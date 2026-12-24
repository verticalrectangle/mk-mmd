//! The scene bake `mk build` writes beside the .blend (bake; v5 adds `lit`): bake.json, bake.bin
//! (float32, offsets marked FLOAT), lit.bin (bytes, offsets marked BYTE) and the view LUT. Everything positional is in
//! glTF's axes: Blender's (x, y, z) is glTF's (x, z, -y).

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::Value;

/// The oldest bake mkr reads: v5 carries the lit scene (lights, materials, meshes, the view LUT).
pub const LIT_VERSION: u32 = 5;

pub struct Bake {
    pub dir: PathBuf,
    pub doc: Doc,
    /// bake.json as JSON (mkr-shade reads the node graphs from it).
    pub raw: Value,
    bin: Bytes,
    lit_bin: Bytes,
    files: BTreeMap<String, Arc<Vec<u8>>>,
    /// Numbers behind bake.bin's (Bake::add).
    more: Vec<f32>,
}

/// A bake made in this process (mk-bake), taken as it is: what `mk build --bake` would write into a folder.
pub struct Held {
    /// The folder it would be in: images it names by a relative path are read from there.
    pub dir: PathBuf,
    /// bake.json.
    pub doc: Value,
    /// bake.bin.
    pub bin: Arc<Vec<f32>>,
    /// lit.bin, padded with zeros to whole words (its offsets stay bytes).
    pub lit: Arc<Vec<u32>>,
    /// The other files it names, by the name it gives them (the view LUTs).
    pub files: BTreeMap<String, Arc<Vec<u8>>>,
}

/// A binary part: a mapped file, or words held here. Both start on a word, as those who read them as numbers need.
enum Bytes {
    None,
    Mapped(memmap2::Mmap),
    Floats(Arc<Vec<f32>>),
    Words(Arc<Vec<u32>>),
}

impl Bytes {
    fn get(&self) -> &[u8] {
        match self {
            Bytes::None => &[],
            Bytes::Mapped(m) => m,
            Bytes::Floats(v) => bytemuck::cast_slice(v),
            Bytes::Words(v) => bytemuck::cast_slice(v),
        }
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct Doc {
    pub version: u32,
    pub fps: f64,
    pub frame0: i64,
    pub frames: usize,
    pub outputs: Vec<OutputRec>,
    #[serde(default)]
    pub shots: Vec<Shot>,
    #[serde(default)]
    pub armatures: Vec<ArmatureRec>,
    #[serde(default)]
    pub cameras: Vec<CameraRec>,
    #[serde(default)]
    pub objects: Vec<ObjectRec>,
    #[serde(default)]
    pub blocks: Vec<BlockRec>,
    #[serde(default)]
    pub medium: Vec<MediumWin>,
    /// How many screen type objects the scene has (v4; their records are `lit.screen`'s).
    #[serde(default, deserialize_with = "null_default")]
    pub screen: usize,
    #[serde(default)]
    pub lit: Option<Lit>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct OutputRec {
    pub name: String,
    pub size: [u32; 2],
}

/// A shot-table entry: Blender frames `from`..`to`, the camera per output, the render-time look per output.
#[derive(Deserialize, Debug, Clone)]
pub struct Shot {
    pub name: String,
    pub from: i64,
    #[serde(default)]
    pub to: i64,
    #[serde(default)]
    pub cameras: BTreeMap<String, String>,
    #[serde(default)]
    pub styles: Option<BTreeMap<String, Value>>,
    #[serde(default)]
    pub plate: bool,
    /// The Blender frames [first, last] its camera is keyed over (a plate's, a transition's): beyond them it is not.
    #[serde(default)]
    pub keyed: Option<[i64; 2]>,
}

impl Shot {
    /// The kind of render-time look (silhouette, vector, reflection) the shot has for `output`, if any.
    pub fn look(&self, output: &str) -> Option<String> {
        let spec = self.styles.as_ref()?.get(output)?;
        let obj = spec.as_object()?;
        obj.keys().next().cloned()
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct ArmatureRec {
    pub name: String,
    pub bones: Vec<String>,
    pub offset: usize,
    /// The frames that have a row, `[first, end]` each; empty: all of them.
    #[serde(default)]
    pub runs: Vec<[usize; 2]>,
}

/// Which row stands on frame `k` where only the frames of `runs` have one (none given: every frame): its own, or the
/// last one before it, or the first.
pub fn row_of(runs: &[[usize; 2]], k: usize) -> usize {
    if runs.is_empty() {
        return k;
    }
    let mut at = 0;
    for &[a, b] in runs {
        if k < b {
            return if k < a { at.max(1) - 1 } else { at + k - a };
        }
        at += b - a;
    }
    at - 1
}

/// A shot camera: per frame at `offset + 15 k` its 3x4 world matrix (column by column), lens (mm), shift x, shift y;
/// at `clip_at + 2 k` its clip range.
#[derive(Deserialize, Debug, Clone)]
pub struct CameraRec {
    pub name: String,
    pub sensor: f64,
    #[serde(default)]
    pub sensor_height: f64,
    #[serde(default = "auto")]
    pub fit: String,
    pub offset: usize,
    pub clip_at: usize,
    #[serde(default)]
    pub fisheye: Option<Value>,
}

fn auto() -> String {
    "AUTO".into()
}

#[derive(Deserialize, Debug, Clone)]
pub struct ObjectRec {
    pub name: String,
    #[serde(rename = "type", default)]
    pub kind: String,
    #[serde(default)]
    pub baked: Option<String>,
    #[serde(default)]
    pub why: Option<String>,
    #[serde(default)]
    pub shows: Vec<[i64; 2]>,
    #[serde(default)]
    pub text: bool,
}

#[derive(Deserialize, Debug, Clone)]
pub struct BlockRec {
    pub name: String,
    #[serde(default)]
    pub why: String,
    #[serde(default)]
    pub shows: Vec<[i64; 2]>,
}

/// A [[medium]] window: Blender frames from <= f < to, the look per output ({} or absent: none).
#[derive(Deserialize, Debug, Clone)]
pub struct MediumWin {
    #[serde(default)]
    pub index: usize,
    pub from: i64,
    pub to: i64,
    #[serde(default)]
    pub styles: BTreeMap<String, Value>,
}

impl MediumWin {
    pub fn look(&self, output: &str) -> Option<String> {
        self.styles.get(output)?.as_object()?.keys().next().cloned()
    }
}

// ============================================================================================================ v5: lit
#[derive(Deserialize, Debug, Clone)]
pub struct Lit {
    #[serde(default = "lit_bin")]
    pub file: String,
    pub view: View,
    #[serde(default)]
    pub film: Film,
    #[serde(default)]
    pub eevee: Value,
    /// Every scene.render property by identifier (motion_blur_position, ...).
    #[serde(default)]
    pub render: Value,
    #[serde(default)]
    pub world: Option<Value>,
    #[serde(default)]
    pub lights: Vec<LightRec>,
    #[serde(default)]
    pub materials: BTreeMap<String, MaterialRec>,
    #[serde(default)]
    pub groups: BTreeMap<String, Value>,
    #[serde(default)]
    pub images: BTreeMap<String, ImageRec>,
    #[serde(default)]
    pub cameras: BTreeMap<String, LitCamera>,
    #[serde(default)]
    pub meshes: Vec<MeshRec>,
    /// Objects Blender renders that the lit bake cannot hold, with the bake frames [k0, k1) they show on.
    #[serde(default)]
    pub left_out: Vec<BlockRec>,
    /// The screen type layer: its meshes, cameras, pass and view (null: the scene has none).
    #[serde(default)]
    pub screen: Option<ScreenRec>,
    /// The layers' points: per key its world position on the frames a layer asks for it.
    #[serde(default, deserialize_with = "null_default")]
    pub points: BTreeMap<String, PointRec>,
}

/// The screen type pass (styles.Looks._screen_pass): its meshes (frame by frame, in the world: the plane z = 0, one unit a
/// frame height), an orthographic camera per output, the samples, and its view transform (Standard) as a LUT.
#[derive(Deserialize, Debug, Clone)]
pub struct ScreenRec {
    #[serde(default)]
    pub meshes: Vec<MeshRec>,
    #[serde(default)]
    pub cameras: BTreeMap<String, ScreenCamera>,
    #[serde(rename = "pass", default)]
    pub pass: ScreenPass,
    pub lut: LutRec,
    #[serde(default)]
    pub zero: Option<[f32; 3]>,
    /// Screen type the bake could not hold: the frames it is on screen keep their layer Blender's.
    #[serde(default, deserialize_with = "null_default")]
    pub left_out: Vec<ScreenLeftOut>,
}

/// A screen type object the bake left out, with the output it is made for (null: every output) and the Blender frames
/// [on, off) it is on screen (null: always).
#[derive(Deserialize, Debug, Clone)]
pub struct ScreenLeftOut {
    pub name: String,
    #[serde(default)]
    pub why: String,
    #[serde(default)]
    pub aspect: Option<String>,
    #[serde(default)]
    pub show: Option<[i64; 2]>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ScreenCamera {
    pub ortho_scale: f32,
    #[serde(default = "auto")]
    pub sensor_fit: String,
    pub clip: [f32; 2],
    /// The 3x4 camera-to-world matrix, column by column, glTF axes.
    pub matrix: [f32; 12],
}

#[derive(Deserialize, Debug, Clone, Default)]
pub struct ScreenPass {
    #[serde(default)]
    pub samples: ScreenSamples,
}

/// EEVEE samples of the pass: `default`, or a look's own ({shot or "medium <i>": {output: n}}).
#[derive(Deserialize, Debug, Clone)]
pub struct ScreenSamples {
    #[serde(default = "sixteen")]
    pub default: u32,
    #[serde(default)]
    pub looks: BTreeMap<String, BTreeMap<String, u32>>,
}

impl Default for ScreenSamples {
    fn default() -> Self {
        ScreenSamples { default: 16, looks: BTreeMap::new() }
    }
}

fn sixteen() -> u32 {
    16
}

/// A layer's world point: x y z per bake frame at FLOAT `offset + 3 k` (NaN where no layer asks for it or the expression
/// failed), the runs of bake frames [k0, k1) and the shot each asks it through, the expression's failures.
#[derive(Deserialize, Debug, Clone)]
pub struct PointRec {
    #[serde(default)]
    pub expr: String,
    pub offset: usize,
    #[serde(default)]
    pub frames: Vec<(i64, i64, String)>,
    #[serde(default)]
    pub errors: Vec<Value>,
}

fn lit_bin() -> String {
    "lit.bin".into()
}

#[derive(Deserialize, Debug, Clone)]
pub struct View {
    #[serde(default)]
    pub transform: String,
    #[serde(default)]
    pub look: String,
    #[serde(default)]
    pub exposure: f64,
    #[serde(default = "one")]
    pub gamma: f64,
    #[serde(default)]
    pub curve: bool,
    #[serde(default)]
    pub display: String,
    #[serde(default = "one")]
    pub dither: f64,
    pub lut: LutRec,
    #[serde(default)]
    pub zero: Option<[f32; 3]>,
    /// [[look.span]]s: the runs of frames seen through another look than the view's own (bake_lit `view`); none: every
    /// frame is seen through `lut`.
    #[serde(default)]
    pub spans: Vec<ViewSpan>,
}

/// A run of frames seen through another look: Blender frames [first, last], that look's LUT and its output for black.
#[derive(Deserialize, Debug, Clone)]
pub struct ViewSpan {
    pub frames: [i64; 2],
    pub lut: LutRec,
    #[serde(default)]
    pub zero: Option<[f32; 3]>,
}

impl View {
    /// The LUTs its frames are seen through, each file once (the view's own first, then the spans' in their order),
    /// with their outputs for black (None: the LUT's first entry); and per span its Blender frames [first, last] and
    /// the index of its LUT among them (`lut_at`).
    pub fn luts(&self) -> (Vec<(&LutRec, Option<[f32; 3]>)>, Vec<([i64; 2], usize)>) {
        let mut luts = vec![(&self.lut, self.lut.zero.or(self.zero))];
        let mut spans = Vec::with_capacity(self.spans.len());
        for s in &self.spans {
            let i = match luts.iter().position(|(r, _)| r.file == s.lut.file) {
                Some(i) => i,
                None => {
                    luts.push((&s.lut, s.lut.zero.or(s.zero)));
                    luts.len() - 1
                }
            };
            spans.push((s.frames, i));
        }
        (luts, spans)
    }
}

/// The index (into `View::luts`) of the LUT Blender frame `frame` is seen through: its span's, else 0, the view's own.
pub fn lut_at(spans: &[([i64; 2], usize)], frame: i64) -> usize {
    spans.iter().find(|(f, _)| f[0] <= frame && frame <= f[1]).map_or(0, |&(_, i)| i)
}

fn one() -> f64 {
    1.0
}

#[derive(Deserialize, Debug, Clone)]
pub struct LutRec {
    pub file: String,
    pub n: usize,
    pub lo: f64,
    pub hi: f64,
    #[serde(default)]
    pub zero: Option<[f32; 3]>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Film {
    #[serde(default = "filter_size")]
    pub filter_size: f64,
    #[serde(default)]
    pub transparent: bool,
}

fn filter_size() -> f64 {
    1.5
}

impl Default for Film {
    fn default() -> Self {
        Film { filter_size: 1.5, transparent: false }
    }
}

/// A light: per frame at `offset + 22 k` (or k = 0 when `frames` is 1): position, forward, right, up, colour, energy,
/// size_x, size_y, spot_size, spot_blend, radius, shown.
#[derive(Deserialize, Debug, Clone)]
pub struct LightRec {
    pub name: String,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub shape: Option<String>,
    #[serde(default)]
    pub use_shadow: bool,
    #[serde(default)]
    pub visible: BTreeMap<String, bool>,
    #[serde(default)]
    pub props: Value,
    #[serde(default = "one_usize")]
    pub frames: usize,
    pub offset: usize,
}

fn one_usize() -> usize {
    1
}

pub const LIGHT_FLOATS: usize = 22;

#[derive(Deserialize, Debug, Clone)]
pub struct MaterialRec {
    #[serde(default)]
    pub settings: Value,
    #[serde(default)]
    pub tree: Option<Value>,
    #[serde(default)]
    pub anim: Vec<AnimRec>,
    /// False: no light's shadow falls on it (an MMD material whose PMX flag "self shadow" is off); a bake from before
    /// the field: true.
    #[serde(default = "yes")]
    pub receives_shadow: bool,
}

/// An animated node socket: `size` floats per frame at `offset + size k` (k = 0 when `frames` is 1).
#[derive(Deserialize, Debug, Clone)]
pub struct AnimRec {
    pub node: String,
    pub socket: String,
    #[serde(default)]
    pub io: String,
    #[serde(default = "one_usize")]
    pub size: usize,
    pub offset: usize,
    #[serde(default = "one_usize")]
    pub frames: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ImageRec {
    #[serde(default)]
    pub file: String,
    #[serde(default)]
    pub colorspace: String,
    #[serde(default)]
    pub alpha_mode: String,
    #[serde(default)]
    pub size: [u32; 2],
    #[serde(default)]
    pub missing: bool,
}

/// A camera's per-frame lens data at `offset + 8 k`: use_dof, focus_distance, fstop, blades, rotation, ratio,
/// ortho_scale, sensor_width.
#[derive(Deserialize, Debug, Clone)]
pub struct LitCamera {
    #[serde(rename = "type", default = "persp")]
    pub kind: String,
    pub offset: usize,
}

fn persp() -> String {
    "PERSP".into()
}

pub const LIT_CAMERA_FLOATS: usize = 8;

#[derive(Deserialize, Debug, Clone)]
pub struct MeshRec {
    pub name: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default, deserialize_with = "null_default")]
    pub materials: Vec<Option<String>>,
    #[serde(default, deserialize_with = "null_default")]
    pub visible: MeshVisible,
    /// The only output the object renders for (mk's per-output objects).
    #[serde(default)]
    pub aspect: Option<String>,
    #[serde(default)]
    pub object: Option<ObjectProps>,
    /// What its materials' Attribute nodes of type Object, Instancer or View Layer read off it, by "KIND:name":
    /// RGBA (as Blender converts the property; zeros where it has none) on every frame.
    #[serde(default, deserialize_with = "null_default")]
    pub object_attrs: BTreeMap<String, ObjectAttrRec>,
    #[serde(default)]
    pub shown: Option<usize>,
    #[serde(default)]
    pub matrix: Option<MatrixRec>,
    #[serde(default)]
    pub armature: Option<String>,
    #[serde(default, deserialize_with = "null_default")]
    pub dqs: bool,
    #[serde(default, deserialize_with = "null_default")]
    pub vertices: usize,
    #[serde(default, deserialize_with = "null_default")]
    pub attributes: BTreeMap<String, AttrRec>,
    #[serde(default)]
    pub triangles: Option<TriRec>,
    #[serde(default, deserialize_with = "null_default")]
    pub slots: Vec<[usize; 3]>,
    #[serde(default)]
    pub morphs: Option<MorphRec>,
    /// A mesh that bends (skinned or shape-keyed): how its normals are rebuilt from its posed vertices on every frame.
    /// Kept as JSON so a bake written before the format settled still opens; `crate::bend` reads it (and refuses an
    /// older record with a clear error).
    #[serde(default)]
    pub bend: Option<Value>,
    #[serde(default)]
    pub by_frame: Option<ByFrame>,
    /// The object whose look record selects it (an instance: its instancer); older bakes leave it out.
    #[serde(default)]
    pub record: Option<String>,
    #[serde(default)]
    pub instance: Option<InstanceRec>,
    /// Screen type: the Blender frames [on, off) it is on screen (null: always), and whether a silhouette reverses it
    /// out of its figure.
    #[serde(default)]
    pub show: Option<[i64; 2]>,
    #[serde(default, deserialize_with = "null_default")]
    pub knockout: bool,
    /// Negative screen type: not laid over the picture but inverting it under its coverage, a layer of its own
    /// (`negative/<f>.png`, crate::layers); never in the screen layer. Never knock-out type too (the text stage refuses
    /// both).
    #[serde(default, deserialize_with = "null_default")]
    pub negative: bool,
}

impl MeshRec {
    /// The object an object pattern matches for this mesh: its `record`, else its instancer, else itself.
    pub fn record_name(&self) -> &str {
        match (&self.record, &self.instance) {
            (Some(r), _) => r,
            (None, Some(i)) => &i.by,
            (None, None) => &self.name,
        }
    }
}

/// A mesh drawn as one instance of `of` by the instancer `by`.
#[derive(Deserialize, Debug, Clone)]
pub struct InstanceRec {
    pub by: String,
    #[serde(default)]
    pub of: String,
}

/// Object properties materials read (Object Info).
#[derive(Deserialize, Debug, Clone)]
pub struct ObjectProps {
    #[serde(default)]
    pub color: Option<[f32; 4]>,
    #[serde(default)]
    pub pass_index: f64,
}

/// An object attribute of a mesh: 4 floats per frame at `offset + 4 k` (k = 0 when `frames` is 1).
#[derive(Deserialize, Debug, Clone)]
pub struct ObjectAttrRec {
    pub offset: usize,
    #[serde(default = "one_usize")]
    pub frames: usize,
}

impl ObjectAttrRec {
    /// Its value on bake frame `k`.
    pub fn at(&self, bake: &Bake, k: usize) -> Result<[f32; 4]> {
        let v = bake.f(self.offset + 4 * if self.frames == 1 { 0 } else { k }, 4)?;
        Ok([v[0], v[1], v[2], v[3]])
    }
}

/// A JSON null as the type's default (the bake writes null for fields a record kind does not use).
fn null_default<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

#[derive(Deserialize, Debug, Clone)]
pub struct MeshVisible {
    #[serde(default = "yes")]
    pub camera: bool,
    #[serde(default = "yes")]
    pub shadow: bool,
    #[serde(default)]
    pub holdout: bool,
}

fn yes() -> bool {
    true
}

impl Default for MeshVisible {
    fn default() -> Self {
        MeshVisible { camera: true, shadow: true, holdout: false }
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct MatrixRec {
    pub offset: usize,
    #[serde(default = "one_usize")]
    pub frames: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct AttrRec {
    pub offset: usize,
    pub comp: usize,
    #[serde(rename = "type", default = "f32_name")]
    pub ty: String,
}

fn f32_name() -> String {
    "f32".into()
}

#[derive(Deserialize, Debug, Clone)]
pub struct TriRec {
    pub offset: usize,
    pub count: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct MorphRec {
    pub names: Vec<String>,
    pub deltas: usize,
    pub values: usize,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ByFrame {
    pub geoms: Vec<Geom>,
    pub frames: Vec<i64>,
    /// Screen type, fitted (bake_lit.py SCREEN; crate::screen_geo decodes it): per bake frame the BYTE offset of its
    /// pose in lit.bin, -1 hidden.
    #[serde(default)]
    pub poses: Option<Vec<i64>>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct Geom {
    pub vertices: usize,
    #[serde(default)]
    pub attributes: BTreeMap<String, AttrRec>,
    pub triangles: TriRec,
    #[serde(default)]
    pub slots: Vec<[usize; 3]>,
    /// A fitted geometry (screen type): its prototypes and islands; `attributes` is then empty, `vertices`, `slots` and
    /// `triangles.count` are the frames' it makes and `triangles.offset` only names it.
    #[serde(default)]
    pub fit: Option<FitRec>,
}

/// A fitted geometry's prototype shapes, its islands (each a prototype through its map) and the attributes its poses
/// hold one value of per island.
#[derive(Deserialize, Debug, Clone)]
pub struct FitRec {
    pub protos: ProtoRec,
    pub islands: IslandsRec,
    /// (attribute key, components)
    #[serde(default)]
    pub attrs: Vec<(String, usize)>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct ProtoRec {
    pub count: usize,
    /// BYTE: u32 x 4 per prototype: first vertex, vertices, first triangle, triangles.
    pub table: usize,
    pub vertices: usize,
    /// Per prototype vertex: position and normal (glTF world), and the attributes that vary over an island.
    pub attributes: BTreeMap<String, AttrRec>,
    /// u32, three per triangle, its prototype's own vertex numbers.
    pub triangles: TriRec,
}

#[derive(Deserialize, Debug, Clone)]
pub struct IslandsRec {
    pub count: usize,
    /// BYTE: u32 x 4 per island: prototype, slot, first vertex, first triangle.
    pub table: usize,
}

impl Bake {
    /// Read bake.json and map bake.bin (and lit.bin when the bake has the lit scene).
    pub fn open(dir: &Path) -> Result<Bake> {
        let doc_path = dir.join("bake.json");
        let text = std::fs::read_to_string(&doc_path)
            .with_context(|| format!("no bake in {}: run `mk build --bake`", dir.display()))?;
        let raw: Value = serde_json::from_str(&text).with_context(|| format!("{} is not JSON", doc_path.display()))?;
        let doc = Doc::deserialize(&raw).with_context(|| format!("{} is not a bake", doc_path.display()))?;
        let bin = map(&dir.join("bake.bin"))?;
        let lit_bin = match &doc.lit {
            Some(lit) => map(&dir.join(&lit.file))?,
            None => Bytes::None,
        };
        if bin.get().len() % 4 != 0 {
            bail!("bake.bin is not a float32 array ({} bytes)", bin.get().len());
        }
        Ok(Bake { dir: dir.to_path_buf(), doc, raw, bin, lit_bin, files: BTreeMap::new(), more: Vec::new() })
    }

    /// A bake made in this process.
    pub fn held(b: Held) -> Result<Bake> {
        let doc = Doc::deserialize(&b.doc).context("the bake held is not one")?;
        Ok(Bake { dir: b.dir, doc, raw: b.doc, bin: Bytes::Floats(b.bin), lit_bin: Bytes::Words(b.lit), files: b.files, more: Vec::new() })
    }

    /// The same bake once more, for a renderer that takes one for itself: its numbers are mapped or shared, not copied.
    pub fn again(&self) -> Result<Bake> {
        let share = |b: &Bytes, file: Option<&str>| -> Result<Bytes> {
            Ok(match (b, file) {
                (Bytes::Mapped(_), Some(f)) => map(&self.dir.join(f))?,
                (Bytes::Floats(v), _) => Bytes::Floats(v.clone()),
                (Bytes::Words(v), _) => Bytes::Words(v.clone()),
                _ => Bytes::None,
            })
        };
        Ok(Bake {
            dir: self.dir.clone(),
            doc: self.doc.clone(),
            raw: self.raw.clone(),
            bin: share(&self.bin, Some("bake.bin"))?,
            lit_bin: share(&self.lit_bin, self.doc.lit.as_ref().map(|l| l.file.as_str()))?,
            files: self.files.clone(),
            more: self.more.clone(),
        })
    }

    /// The bytes of a file the bake names (a view LUT).
    pub fn file(&self, name: &str) -> Result<Cow<'_, [u8]>> {
        if let Some(b) = self.files.get(name) {
            return Ok(Cow::Borrowed(b));
        }
        let path = self.dir.join(name);
        std::fs::read(&path).map(Cow::Owned).with_context(|| format!("cannot read {}", path.display()))
    }

    /// The bake refuses to be drawn lit without v5's `lit` (`mk build --bake` writes it).
    pub fn lit(&self) -> Result<&Lit> {
        match &self.doc.lit {
            Some(l) if self.doc.version >= LIT_VERSION => Ok(l),
            _ => bail!(
                "the bake in {} (version {}) has no lit scene: mkr needs version {LIT_VERSION} (`mk build --bake`)",
                self.dir.display(),
                self.doc.version
            ),
        }
    }

    /// bake.bin as float32.
    pub fn floats(&self) -> &[f32] {
        bytemuck::cast_slice(self.bin.get())
    }

    /// `n` floats of bake.bin, or of those added behind it, from `offset`.
    pub fn f(&self, offset: usize, n: usize) -> Result<&[f32]> {
        let all = self.floats();
        let more = || self.more.get(offset.checked_sub(all.len())?..)?.get(..n);
        all.get(offset..offset + n).or_else(more)
            .with_context(|| format!("bake.bin is too short: floats {offset}..{} of {}", offset + n, all.len()))
    }

    /// Adds numbers the scene does not have (a camera of the caller's, to look at it from elsewhere); where they begin, as
    /// a record's offset gives it.
    pub fn add(&mut self, numbers: &[f32]) -> usize {
        let at = self.floats().len() + self.more.len();
        self.more.extend_from_slice(numbers);
        at
    }

    /// lit.bin's bytes.
    pub fn lit_bytes(&self) -> &[u8] {
        self.lit_bin.get()
    }

    /// `n` bytes of lit.bin from `offset`.
    pub fn bytes(&self, offset: usize, n: usize) -> Result<&[u8]> {
        let all = self.lit_bytes();
        all.get(offset..offset + n)
            .with_context(|| format!("lit.bin is too short: bytes {offset}..{} of {}", offset + n, all.len()))
    }

    pub fn camera(&self, name: &str) -> Option<&CameraRec> {
        self.doc.cameras.iter().find(|c| c.name == name)
    }

    pub fn output(&self, name: &str) -> Option<&OutputRec> {
        self.doc.outputs.iter().find(|o| o.name == name)
    }

    /// Bake frame index of a Blender frame, if the clip has it.
    pub fn k(&self, frame: i64) -> Option<usize> {
        let k = frame - self.doc.frame0;
        (k >= 0 && (k as usize) < self.doc.frames).then_some(k as usize)
    }
}

fn map(path: &Path) -> Result<Bytes> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    if file.metadata()?.len() == 0 {
        return Ok(Bytes::None);
    }
    // SAFETY: the bake is written once by `mk build` and only read while mkr runs.
    let m = unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("cannot map {}", path.display()))?;
    Ok(Bytes::Mapped(m))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(spans: Value) -> View {
        let lut = |file: &str| serde_json::json!({"file": file, "n": 65, "lo": -12.5, "hi": 12.5});
        let mut doc = serde_json::json!({"transform": "AgX", "lut": lut("view_lut.bin"), "zero": [0.0, 0.0, 0.0]});
        if let Value::Array(items) = spans {
            doc["spans"] = Value::Array(items.into_iter().map(|s| {
                serde_json::json!({"frames": s[0], "lut": lut(s[1].as_str().unwrap()), "zero": s[2]})
            }).collect());
        }
        View::deserialize(&doc).unwrap()
    }

    /// A frame without a row holds the last one before it, or the first; without runs every frame has its own.
    #[test]
    fn a_frame_without_a_row_holds_the_last_before_it() {
        let runs = [[0, 1], [4, 6], [9, 10]];
        assert_eq!((0..12).map(|k| row_of(&runs, k)).collect::<Vec<_>>(), [0, 0, 0, 0, 1, 2, 2, 2, 2, 3, 3, 3]);
        assert_eq!(row_of(&[[3, 5]], 1), 0);
        assert_eq!(row_of(&[], 7), 7);
    }

    #[test]
    fn a_frame_is_seen_through_its_spans_lut() {
        // two runs of one look and one of another, between them frames of the view's own
        let v = view(serde_json::json!([[[11, 20], "view_lut_0.bin", [0.1, 0.1, 0.1]],
                                         [[25, 25], "view_lut_1.bin", [0.2, 0.2, 0.2]],
                                         [[26, 30], "view_lut_0.bin", [0.1, 0.1, 0.1]]]));
        let (luts, spans) = v.luts();
        let files: Vec<&str> = luts.iter().map(|(r, _)| r.file.as_str()).collect();
        assert_eq!(files, ["view_lut.bin", "view_lut_0.bin", "view_lut_1.bin"], "each look once, the view's own first");
        assert_eq!(luts[1].1, Some([0.1, 0.1, 0.1]));
        let at = |f| lut_at(&spans, f);
        assert_eq!([at(10), at(11), at(20), at(21), at(24)], [0, 1, 1, 0, 0], "a span's first and last frame are its");
        assert_eq!([at(25), at(26), at(30), at(31)], [2, 1, 1, 0]);
    }

    #[test]
    fn without_spans_every_frame_is_seen_through_the_views_own() {
        let v = view(Value::Null);
        let (luts, spans) = v.luts();
        assert_eq!(luts.len(), 1);
        assert_eq!(luts[0].1, Some([0.0, 0.0, 0.0]));
        assert!(spans.is_empty());
        assert_eq!(lut_at(&spans, 11), 0);
    }
}
