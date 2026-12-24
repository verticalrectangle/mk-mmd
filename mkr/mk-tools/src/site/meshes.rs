//! The meshes the site's server cuts: a .glb read back as world-space triangles in glTF's axes (+Y up), exactly as the page's
//! viewer draws it, so a section the server computes lies on what the person sees.

use std::path::Path;

use anyhow::{Context, Result, bail};
use glam::{DMat3, DMat4, DQuat, DVec3};
use mk_base::pyjson;
use serde_json::Value;

use crate::common::{items, read};

/// The JSON and the binary piece of a .glb.
pub fn parts(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let word = |at: usize| Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize);
    if data.get(..4)? != b"glTF" {
        return None;
    }
    let n = word(12)?;
    let json = data.get(20..20 + n)?;
    let binary = word(20 + n).and_then(|len| data.get(28 + n..28 + n + len)).unwrap_or_default();
    Some((json, binary))
}

fn numbers<const K: usize>(v: &Value) -> Option<[f64; K]> {
    items(v).iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
}

fn placed(n: &Value) -> DMat4 {
    if let Some(m) = numbers::<16>(&n["matrix"]) {
        return DMat4::from_cols_array(&m);
    }
    let turn = DQuat::from_array(numbers(&n["rotation"]).unwrap_or([0.0, 0.0, 0.0, 1.0]));
    let size = DVec3::from(numbers(&n["scale"]).unwrap_or([1.0; 3]));
    DMat4::from_scale_rotation_translation(size, turn, numbers(&n["translation"]).unwrap_or([0.0; 3]).into())
}

struct Reader<'a> {
    doc: &'a Value,
    binary: &'a [u8],
    v: Vec<DVec3>,
    t: Vec<[u32; 3]>,
    /// Where the points an accessor gave a node begin.
    known: Vec<((usize, usize), u32)>,
}

impl Reader<'_> {
    fn accessor(&self, i: usize) -> Option<Vec<f64>> {
        let a = &self.doc["accessors"][i];
        let view = &self.doc["bufferViews"][a["bufferView"].as_u64()? as usize];
        let comps = match a["type"].as_str()? {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            "VEC4" => 4,
            _ => 16,
        };
        let kind = a["componentType"].as_u64()?;
        let (size, most) = match kind {
            5120 => (1, i8::MAX as f64),
            5121 => (1, u8::MAX as f64),
            5122 => (2, i16::MAX as f64),
            5123 => (2, u16::MAX as f64),
            5125 => (4, u32::MAX as f64),
            5126 => (4, 1.0),
            _ => return None,
        };
        let by = if a["normalized"] == true { most } else { 1.0 };
        let offset = |v: &Value| v["byteOffset"].as_u64().unwrap_or(0) as usize;
        let start = offset(view) + offset(a);
        let stride = view["byteStride"].as_u64().map_or(size * comps, |s| s as usize);
        let count = a["count"].as_u64()? as usize;
        let mut out = Vec::with_capacity(count * comps);
        for row in 0..count {
            for c in 0..comps {
                let at = start + row * stride + c * size;
                let b = self.binary.get(at..at + size)?;
                let v = match (kind, b) {
                    (5120, &[a]) => a as i8 as f64,
                    (5121, &[a]) => a as f64,
                    (5122, &[a, b]) => i16::from_le_bytes([a, b]) as f64,
                    (5123, &[a, b]) => u16::from_le_bytes([a, b]) as f64,
                    (5125, &[a, b, c, d]) => u32::from_le_bytes([a, b, c, d]) as f64,
                    (_, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]) as f64,
                    _ => return None,
                };
                out.push(v / by);
            }
        }
        Some(out)
    }

    fn walk(&mut self, ni: usize, parent: DMat4) -> Option<()> {
        let doc = self.doc;
        let node = &doc["nodes"][ni];
        let m = parent * placed(node);
        let mirrored = DMat3::from_mat4(m).determinant() < 0.0;
        let mesh = node["mesh"].as_u64().map(|i| &doc["meshes"][i as usize]);
        for prim in mesh.map_or(&[][..], |m| items(&m["primitives"])) {
            if prim["mode"].as_u64().unwrap_or(4) != 4 {
                continue;
            }
            let at = prim["attributes"]["POSITION"].as_u64()? as usize;
            let base = match self.known.iter().find(|k| k.0 == (ni, at)) {
                Some(k) => k.1,
                None => {
                    let base = self.v.len() as u32;
                    let points = self.accessor(at)?;
                    self.v.extend(points.chunks_exact(3).map(|p| m.transform_point3(DVec3::new(p[0], p[1], p[2]))));
                    self.known.push(((ni, at), base));
                    base
                }
            };
            let index: Vec<u32> = match prim["indices"].as_u64() {
                Some(i) => self.accessor(i as usize)?.into_iter().map(|v| v as u32).collect(),
                None => (0..doc["accessors"][at]["count"].as_u64()? as u32).collect(),
            };
            self.t.extend(index.chunks_exact(3).map(|t| {
                let [a, b, c] = [t[0] + base, t[1] + base, t[2] + base];
                if mirrored { [a, c, b] } else { [a, b, c] }
            }));
        }
        for c in items(&node["children"]) {
            self.walk(c.as_u64()? as usize, m)?;
        }
        Some(())
    }
}

/// Every triangle of the .glb's scene, its node's transform applied: the points and the triangles.
pub fn read_glb(path: &Path) -> Result<(Vec<DVec3>, Vec<[u32; 3]>)> {
    let data = read(path)?;
    let (json, binary) = parts(&data).with_context(|| format!("{}: not a .glb", path.display()))?;
    let doc = pyjson::loads(json)?;
    let mut r = Reader { doc: &doc, binary, v: Vec::new(), t: Vec::new(), known: Vec::new() };
    let scene = &doc["scenes"][doc["scene"].as_u64().unwrap_or(0) as usize];
    for n in items(&scene["nodes"]) {
        let walked = n.as_u64().and_then(|n| r.walk(n as usize, DMat4::IDENTITY));
        walked.with_context(|| format!("{}: a mesh of it cannot be read", path.display()))?;
    }
    if r.t.is_empty() {
        bail!("{}: no triangles", path.display());
    }
    Ok((r.v, r.t))
}
