//! A posed model as one binary glTF 2.0 file with its textures inside (`model/glb.py`), for any viewer that turns and zooms.
//!
//! Model space (metres, Z up, -Y forward, +X her left) becomes glTF's (+Y up, +Z forward): (x, y, z) -> (x, z, -y).
//! Triangles are clockwise here and counter-clockwise there, so each is written reversed; UVs are the same. Every drawn
//! material is a primitive over the same vertices: its texture, its diffuse alpha, blended when either is see-through.

use crate::lab::Model;
use anyhow::{Context, Result, ensure};
use glam::{DVec3, dvec3};
use image::{ImageDecoder, ImageEncoder, ImageFormat, ImageReader};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::{Path, PathBuf};

/// A texture is blended when a texel's alpha is below this.
const SEE_THROUGH: u8 = 250;
pub(crate) const VERTICES: Option<u32> = Some(34962);
pub(crate) const INDICES: Option<u32> = Some(34963);

/// A model-space vector in glTF's axes.
pub fn gl(v: DVec3) -> DVec3 {
    dvec3(v.x, v.z, -v.y)
}

/// The texture as PNG bytes (its own, when it is one), and whether it can be seen through.
pub fn png(path: &Path) -> Result<(Vec<u8>, bool)> {
    let said = || path.display().to_string();
    let data = std::fs::read(path).with_context(said)?;
    let reader = ImageReader::new(Cursor::new(&data)).with_guessed_format()?;
    let own = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("png")) && reader.format() == Some(ImageFormat::Png);
    if own && !reader.into_decoder().with_context(said)?.color_type().has_alpha() {
        return Ok((data, false)); // no need to look at its pixels
    }
    let im = crate::picture::open(path)?;
    let alpha = im.color().has_alpha();
    let see = |p: &image::Rgba<u8>| p.0[3] < SEE_THROUGH;
    let mut out = Vec::new();
    let to = image::codecs::png::PngEncoder::new(&mut out);
    if !alpha {
        let im = im.into_rgb8();
        to.write_image(&im, im.width(), im.height(), image::ExtendedColorType::Rgb8)?;
        return Ok((out, false));
    }
    let im = im.into_rgba8();
    let see = im.pixels().any(see);
    if own {
        return Ok((data, see));
    }
    to.write_image(&im, im.width(), im.height(), image::ExtendedColorType::Rgba8)?;
    Ok((out, see))
}

/// A glTF component type.
#[derive(Clone, Copy)]
pub(crate) enum Of {
    U16 = 5123,
    U32 = 5125,
    F32 = 5126,
}

/// The binary chunk being filled: its views, all on four bytes, and the accessors into them.
#[derive(Default)]
pub(crate) struct Bin {
    pub bytes: Vec<u8>,
    pub views: Vec<Value>,
    pub accessors: Vec<Value>,
}

fn corners(rows: &[[f32; 3]], from: Option<[f32; 3]>) -> [[f32; 3]; 2] {
    let (lo, hi) = from.map_or(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |f| (f, f));
    rows.iter().fold([lo, hi], |[lo, hi], r| {
        [std::array::from_fn(|i| lo[i].min(r[i])), std::array::from_fn(|i| hi[i].max(r[i]))]
    })
}

impl Bin {
    pub fn view(&mut self, data: &[u8], target: Option<u32>) -> usize {
        self.bytes.resize(self.bytes.len().next_multiple_of(4), 0);
        let mut v = json!({"buffer": 0, "byteOffset": self.bytes.len(), "byteLength": data.len()});
        if let Some(t) = target {
            v["target"] = t.into();
        }
        self.views.push(v);
        self.bytes.extend_from_slice(data);
        self.views.len() - 1
    }

    fn push(&mut self, accessor: Value) -> usize {
        self.accessors.push(accessor);
        self.accessors.len() - 1
    }

    pub fn acc<T: bytemuck::NoUninit>(&mut self, rows: &[T], kind: &str, of: Of, target: Option<u32>) -> usize {
        let view = self.view(bytemuck::cast_slice(rows), target);
        self.push(json!({"bufferView": view, "componentType": of as u32, "count": rows.len(), "type": kind}))
    }

    /// Places, with the box they fill (which glTF asks for).
    pub fn places(&mut self, rows: &[[f32; 3]]) -> usize {
        let i = self.acc(rows, "VEC3", Of::F32, VERTICES);
        let [lo, hi] = corners(rows, None);
        self.accessors[i]["min"] = json!(lo.map(f64::from));
        self.accessors[i]["max"] = json!(hi.map(f64::from));
        i
    }

    /// `n` zeros but for `rows` at the rising places `at`: a morph.
    pub fn sparse(&mut self, n: usize, at: &[u32], rows: &[[f32; 3]]) -> usize {
        let [lo, hi] = corners(rows, Some([0.0; 3]));
        let indices = self.view(bytemuck::cast_slice(at), None);
        let values = self.view(bytemuck::cast_slice(rows), None);
        self.push(json!({
            "componentType": Of::F32 as u32, "count": n, "type": "VEC3", "min": lo.map(f64::from), "max": hi.map(f64::from),
            "sparse": {
                "count": at.len(), "indices": {"bufferView": indices, "componentType": Of::U32 as u32},
                "values": {"bufferView": values},
            },
        }))
    }
}

/// The textures inside a file, each once.
#[derive(Default)]
pub(crate) struct Images {
    pub images: Vec<Value>,
    pub textures: Vec<Value>,
    by: HashMap<PathBuf, (usize, bool)>,
    /// Read already, not yet in the file.
    ready: HashMap<PathBuf, (Vec<u8>, bool)>,
}

impl Images {
    /// The textures a model will ask for, read side by side.
    pub fn read<'p>(paths: impl IntoIterator<Item = &'p PathBuf>) -> Result<Images> {
        let paths: HashSet<&PathBuf> = paths.into_iter().collect();
        let ready = paths.into_par_iter().map(|p| Ok((p.clone(), png(p)?))).collect::<Result<_>>()?;
        Ok(Images { ready, ..Images::default() })
    }

    /// The texture's number, and whether it can be seen through.
    pub fn of(&mut self, bin: &mut Bin, path: &Path) -> Result<(usize, bool)> {
        if let Some(t) = self.by.get(path) {
            return Ok(*t);
        }
        let (data, see) = match self.ready.remove(path) {
            Some(r) => r,
            None => png(path)?,
        };
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        self.images.push(json!({"bufferView": bin.view(&data, None), "mimeType": "image/png", "name": name}));
        self.textures.push(json!({"sampler": 0, "source": self.images.len() - 1}));
        let t = (self.textures.len() - 1, see);
        self.by.insert(path.to_owned(), t);
        Ok(t)
    }

    /// Puts them, and the way they are sampled, into the document.
    pub fn finish(self, doc: &mut Value) {
        if !self.images.is_empty() {
            doc["images"] = self.images.into();
            doc["textures"] = self.textures.into();
            doc["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]);
        }
    }
}

/// The file's bytes from the document (its accessors, buffer and views put in here) and the binary chunk.
pub(crate) fn pack(mut doc: Value, mut bin: Bin) -> Result<Vec<u8>> {
    bin.bytes.resize(bin.bytes.len().next_multiple_of(4), 0);
    doc["accessors"] = bin.accessors.into();
    doc["buffers"] = json!([{"byteLength": bin.bytes.len()}]);
    doc["bufferViews"] = bin.views.into();
    let mut js = serde_json::to_vec(&doc)?;
    js.resize(js.len().next_multiple_of(4), b' ');
    let whole = 12 + 8 + js.len() + 8 + bin.bytes.len();
    let word = |n: usize| u32::try_from(n).map(u32::to_le_bytes).context("the model is too large for a .glb (4 GB)");
    let mut out = Vec::with_capacity(whole);
    out.extend(b"glTF\x02\0\0\0");
    out.extend(word(whole)?);
    out.extend(word(js.len())?);
    out.extend(b"JSON");
    out.extend(js);
    out.extend(word(bin.bytes.len())?);
    out.extend(b"BIN\0");
    out.extend(bin.bytes);
    Ok(out)
}

/// The file written whole or not at all.
pub(crate) fn save(path: &Path, data: &[u8]) -> Result<()> {
    let said = || path.display().to_string();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(said)?;
    }
    let tmp = path.with_file_name(format!(".{}.tmp", path.file_name().unwrap_or_default().to_string_lossy()));
    std::fs::write(&tmp, data).and_then(|()| std::fs::rename(&tmp, path)).with_context(said)
}

/// What was written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Report {
    pub vertices: usize,
    pub triangles: usize,
    pub materials: usize,
    pub images: usize,
    pub bytes: usize,
}

/// Writes the model as it stands in `verts` and `normals` (what [`Model::deform`] gives). `keep`: only these triangles, and
/// the vertices they use, so a viewer frames them alone; `extras`: anything to go with the node.
pub fn write(
    path: &Path, m: &Model, verts: &[DVec3], normals: &[DVec3], name: Option<&str>, extras: Option<Value>, keep: Option<&[bool]>,
) -> Result<Report> {
    let drawn = |t: usize| keep.is_none_or(|k| k[t]) && !m.hidden[m.tri_mat[t] as usize];
    let mut by_mat = vec![Vec::new(); m.mat_names.len()];
    let mut new = vec![u32::MAX; verts.len()];
    for t in (0..m.tris.len()).filter(|&t| drawn(t)) {
        m.tris[t].iter().for_each(|&v| new[v as usize] = 0);
        by_mat[m.tri_mat[t] as usize].push(m.tris[t]);
    }
    let used: Vec<usize> = (0..new.len()).filter(|&v| new[v] == 0).collect();
    ensure!(!used.is_empty(), "{}: no drawn triangles to write", m.label);
    used.iter().zip(0..).for_each(|(&v, i)| new[v] = i);
    let turned = |all: &[DVec3]| used.iter().map(|&v| gl(all[v]).as_vec3().to_array()).collect::<Vec<_>>();

    let mut bin = Bin::default();
    let pos = bin.places(&turned(verts));
    let normal = bin.acc(&turned(normals), "VEC3", Of::F32, VERTICES);
    let uv = bin.acc(&used.iter().map(|&v| m.uv[v]).collect::<Vec<_>>(), "VEC2", Of::F32, VERTICES);
    let textures = m.textures.iter().zip(&by_mat).filter(|(_, t)| !t.is_empty()).filter_map(|(p, _)| p.as_ref()).filter(|p| p.is_file());
    let mut images = Images::read(textures)?;
    let (mut materials, mut primitives) = (Vec::new(), Vec::new());
    for (i, tris) in by_mat.iter().enumerate().filter(|(_, t)| !t.is_empty()) {
        let [r, g, b, a] = m.rgba[i].map(|v| v.clamp(0.0, 1.0));
        let mut pbr = json!({"metallicFactor": 0.0, "roughnessFactor": 0.85});
        let mut see = a < 0.999;
        match m.textures[i].as_ref().filter(|p| p.is_file()) {
            Some(p) => {
                let (t, through) = images.of(&mut bin, p)?;
                see |= through;
                // MMD lights a texture by its diffuse: the hue is kept at full brightness, white stays white
                let top = r.max(g).max(b);
                let [r, g, b] = if top > 1e-6 { [r / top, g / top, b / top] } else { [1.0; 3] };
                pbr["baseColorTexture"] = json!({"index": t});
                pbr["baseColorFactor"] = json!([r, g, b, a]);
            }
            None => pbr["baseColorFactor"] = json!([r, g, b, a]),
        }
        materials.push(json!({
            "name": m.mat_names[i], "pbrMetallicRoughness": pbr, "alphaMode": if see { "BLEND" } else { "OPAQUE" },
            "doubleSided": m.double_sided[i],
        }));
        let turned: Vec<u32> = tris.iter().flat_map(|&[a, b, c]| [a, c, b]).map(|v| new[v as usize]).collect();
        let indices = bin.acc(&turned, "SCALAR", Of::U32, INDICES);
        primitives.push(json!({
            "attributes": {"POSITION": pos, "NORMAL": normal, "TEXCOORD_0": uv}, "indices": indices, "material": materials.len() - 1,
        }));
    }
    let title = name.filter(|n| !n.is_empty()).or(Some(&m.names[0][..]).filter(|n| !n.is_empty())).unwrap_or(&m.label);
    let mut doc = json!({
        "asset": {"version": "2.0", "generator": "mk-mmd model glb"}, "scene": 0, "scenes": [{"name": title, "nodes": [0]}],
        "nodes": [{"name": title, "mesh": 0}], "meshes": [{"name": title, "primitives": primitives}],
    });
    if let Some(e) = extras {
        doc["nodes"][0]["extras"] = e;
    }
    let (materials_n, images_n) = (materials.len(), images.images.len());
    doc["materials"] = materials.into();
    images.finish(&mut doc);
    let out = pack(doc, bin)?;
    save(path, &out)?;
    Ok(Report {
        vertices: used.len(),
        triangles: by_mat.iter().map(Vec::len).sum(),
        materials: materials_n,
        images: images_n,
        bytes: out.len(),
    })
}
