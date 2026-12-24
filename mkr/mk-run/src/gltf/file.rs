//! A glTF 2.0 file, `.glb` or `.gltf`: its document and the arrays its accessors name.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result, anyhow, bail, ensure};
use mk_base::reads;
use serde_json::Value;

/// The extensions a file may require that are read.
const READ: [&str; 4] = ["KHR_materials_emissive_strength", "KHR_materials_unlit", "KHR_mesh_quantization", "KHR_texture_transform"];

pub struct File {
    pub doc: Value,
    buffers: Vec<Vec<u8>>,
    dir: std::path::PathBuf,
}

/// The items of an array of the document.
pub fn items(v: &Value) -> impl Iterator<Item = &Value> {
    v.as_array().into_iter().flatten()
}

/// A number that is a place in an array.
pub fn at(v: &Value) -> Option<usize> {
    v.as_u64().map(|i| i as usize)
}

/// The numbers of an array.
pub fn numbers<const N: usize>(v: &Value) -> Option<[f64; N]> {
    v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
}

/// The two chunks of a `.glb`: the document, the bytes beside it.
fn chunks(b: &[u8]) -> Option<(&[u8], &[u8])> {
    let word = |i: usize| Some(u32::from_le_bytes(b.get(i..i + 4)?.try_into().ok()?) as usize);
    let doc = b.get(20..20 + word(12)?).filter(|_| &b[16..20] == b"JSON")?;
    let next = 20 + doc.len();
    let bin = match word(next) {
        Some(n) if b.get(next + 4..next + 8) == Some(b"BIN\0") => b.get(next + 8..next + 8 + n)?,
        _ => &[],
    };
    Some((doc, bin))
}

/// The bytes a `data:` address holds in base 64.
fn inline(uri: &str) -> Result<Vec<u8>> {
    let (head, text) = uri.split_once(',').context("a data address without data")?;
    ensure!(head.ends_with(";base64"), "a data address that is not in base 64");
    let mut out = Vec::with_capacity(text.len() * 3 / 4);
    let (mut bits, mut n) = (0u32, 0);
    for c in text.bytes().filter(|c| *c != b'=') {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => bail!("a data address that is not in base 64"),
        };
        (bits, n) = (bits << 6 | u32::from(v), n + 6);
        if n >= 8 {
            n -= 8;
            out.push((bits >> n) as u8);
        }
    }
    Ok(out)
}

/// A file's name as an address writes it (`my%20cup.bin`).
fn unescaped(uri: &str) -> String {
    let b = uri.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        let code = uri.get(i + 1..i + 3).filter(|_| b[i] == b'%').and_then(|h| u8::from_str_radix(h, 16).ok());
        out.push(code.unwrap_or(b[i]));
        i += if code.is_some() { 3 } else { 1 };
    }
    String::from_utf8_lossy(&out).into_owned()
}

impl File {
    pub fn open(path: &Path) -> Result<File> {
        let bytes = reads::read(path)?;
        let binary = bytes.starts_with(b"glTF");
        let (text, bin) = if binary { chunks(&bytes).context("the file is cut short")? } else { (&bytes[..], &[][..]) };
        let doc: Value = serde_json::from_slice(text).context("it is no glTF file")?;
        let version = doc["asset"]["version"].as_str().unwrap_or("none");
        ensure!(version.starts_with("2."), "it is of glTF version {version}; mk reads 2.0");
        let needs: Vec<&str> = items(&doc["extensionsRequired"]).filter_map(Value::as_str).filter(|e| !READ.contains(e)).collect();
        ensure!(needs.is_empty(), "it cannot be read without {}: export it without compression or extensions", needs.join(", "));
        let dir = path.parent().unwrap_or(Path::new("")).to_path_buf();
        let mut f = File { doc, buffers: Vec::new(), dir };
        for (i, b) in items(&f.doc["buffers"]).enumerate() {
            let data = match b["uri"].as_str() {
                Some(uri) => f.address(uri)?,
                None => {
                    ensure!(i == 0 && binary, "buffer {i} names no file");
                    bin.to_vec()
                }
            };
            f.buffers.push(data);
        }
        Ok(f)
    }

    fn address(&self, uri: &str) -> Result<Vec<u8>> {
        if uri.starts_with("data:") {
            return inline(uri);
        }
        let path = self.dir.join(unescaped(uri));
        reads::read(&path).with_context(|| format!("it names {}, which cannot be read", path.display()))
    }

    /// The bytes of a buffer view, and the step between its items when it says one.
    fn view(&self, i: usize) -> Result<(&[u8], Option<usize>)> {
        let v = &self.doc["bufferViews"][i];
        let from = at(&v["byteOffset"]).unwrap_or(0);
        let len = at(&v["byteLength"]).with_context(|| format!("there is no buffer view {i}"))?;
        let b = self.buffers.get(at(&v["buffer"]).unwrap_or(usize::MAX)).and_then(|b| b.get(from..from + len));
        Ok((b.with_context(|| format!("buffer view {i} ends past the file"))?, at(&v["byteStride"])))
    }

    /// `n` items of `N` numbers of type `kind`, from byte `from` of a view. A normalized whole number is a share of its largest.
    fn column<const N: usize>(&self, view: usize, from: usize, n: usize, kind: u64, share: bool) -> Result<Vec<[f64; N]>> {
        let (b, step) = self.view(view)?;
        let size = match kind {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            k => bail!("numbers of the unknown type {k}"),
        };
        let step = step.unwrap_or(size * N);
        ensure!(n == 0 || from + step * (n - 1) + size * N <= b.len(), "an accessor ends past its buffer view");
        let whole = |v: f64, top: f64| if share { (v / top).max(-1.0) } else { v };
        let number = |at: usize| match kind {
            5120 => whole(f64::from(b[at] as i8), 127.0),
            5121 => whole(f64::from(b[at]), 255.0),
            5122 => whole(f64::from(i16::from_le_bytes([b[at], b[at + 1]])), 32767.0),
            5123 => whole(f64::from(u16::from_le_bytes([b[at], b[at + 1]])), 65535.0),
            5125 => f64::from(u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])),
            _ => f64::from(f32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])),
        };
        Ok((0..n).map(|i| std::array::from_fn(|k| number(from + i * step + k * size))).collect())
    }

    /// The rows of accessor `i`, `N` numbers each.
    pub fn rows<const N: usize>(&self, i: usize) -> Result<Vec<[f64; N]>> {
        let a = &self.doc["accessors"][i];
        let name = a["type"].as_str().ok_or_else(|| anyhow!("there is no accessor {i}"))?;
        let wide = match name { "SCALAR" => 1, "VEC2" => 2, "VEC3" => 3, "VEC4" => 4, "MAT4" => 16, _ => 0 };
        ensure!(wide == N, "accessor {i} is of {name}, not of {N} numbers");
        let (n, kind, share) = (at(&a["count"]).unwrap_or(0), a["componentType"].as_u64().unwrap_or(0), a["normalized"] == true);
        let from = |v: &Value| at(&v["byteOffset"]).unwrap_or(0);
        let mut out = match at(&a["bufferView"]) {
            Some(v) => self.column(v, from(a), n, kind, share)?,
            None => vec![[0.0; N]; n],
        };
        if let Some(count) = at(&a["sparse"]["count"]) {
            let (places, values) = (&a["sparse"]["indices"], &a["sparse"]["values"]);
            let view = |v: &Value| at(&v["bufferView"]).with_context(|| format!("accessor {i} says nothing of its sparse values"));
            let to = self.column::<1>(view(places)?, from(places), count, places["componentType"].as_u64().unwrap_or(0), false)?;
            let rows = self.column::<N>(view(values)?, from(values), count, kind, share)?;
            for ([k], row) in to.into_iter().zip(rows) {
                *out.get_mut(k as usize).with_context(|| format!("accessor {i} has a sparse value past its end"))? = row;
            }
        }
        Ok(out)
    }

    /// The bytes of image `i`: a whole image file.
    pub fn image(&self, i: usize) -> Result<Vec<u8>> {
        let m = &self.doc["images"][i];
        match (at(&m["bufferView"]), m["uri"].as_str()) {
            (Some(v), _) => Ok(self.view(v)?.0.to_vec()),
            (None, Some(uri)) => self.address(uri),
            _ => bail!("image {i} is nowhere"),
        }
    }

    /// The extensions its objects carry, but for those that are read.
    pub fn others(&self) -> BTreeSet<String> {
        fn walk(v: &Value, out: &mut BTreeSet<String>) {
            match v {
                Value::Object(m) => {
                    if let Some(e) = m.get("extensions").and_then(Value::as_object) {
                        out.extend(e.keys().filter(|k| !READ.contains(&k.as_str())).cloned());
                    }
                    m.iter().filter(|(k, _)| *k != "extras").for_each(|(_, v)| walk(v, out));
                }
                Value::Array(a) => a.iter().for_each(|v| walk(v, out)),
                _ => {}
            }
        }
        let mut out = BTreeSet::new();
        walk(&self.doc, &mut out);
        out
    }
}
