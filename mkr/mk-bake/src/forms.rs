//! `clip.forms`: the meshes the clip search draws, as they are at rest, for a camera searched again when the parts that
//! made them are gone. A header (JSON: each mesh's names, where its arrays are, their hash), then the arrays, each mesh's on
//! 16 bytes. Read through a map of the file.
//!
//! Only what the search reads is kept: no normals; of a mesh of triangles (and of one nothing deforms) the triangles
//! alone; of a shape key the vertices it moves.

use std::collections::HashMap;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use bytemuck::{Pod, cast_slice};
use mkr_rig::meshcache::{Attribute, Mesh, NormalsDomain, Numbers};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 8] = b"mkforms2";
const PAGE: usize = 16;

/// The file's name in the bake's folder.
pub const NAME: &str = "clip.forms";

#[derive(Serialize, Deserialize)]
struct Head {
    /// The object it is the mesh of.
    of: String,
    name: String,
    /// Its faces are its triangles, `corner_verts` their corners.
    triangles: bool,
    groups: Vec<String>,
    keys: Option<Vec<String>>,
    /// Name, domain, which numbers.
    attributes: Vec<(String, String, u8)>,
    uv: bool,
    evaluated: bool,
    /// Bytes of each array, in the order they are written.
    sizes: Vec<usize>,
    /// Where they begin, from the end of the header.
    at: usize,
    hash: String,
}

#[derive(Default)]
struct Out {
    sizes: Vec<usize>,
    bytes: Vec<u8>,
}

impl Out {
    fn put<T: Pod>(&mut self, v: &[T]) {
        let b: &[u8] = cast_slice(v);
        self.sizes.push(b.len());
        self.bytes.extend_from_slice(b);
    }
}

fn pack(of: &str, m: &Mesh) -> (Head, Vec<u8>) {
    let mut o = Out::default();
    let bools = |v: &[bool]| v.iter().map(|&b| u8::from(b)).collect::<Vec<u8>>();
    let still = m.evaluated || m.deform_groups.is_empty() && m.shape_keys.is_none();
    let triangles = still || m.face_offsets.windows(2).all(|w| w[1] - w[0] == 3);
    o.put(&m.positions);
    if triangles {
        let corners: Vec<u32> = m.tri_corners.as_flattened().iter().map(|&c| m.corner_verts[c as usize]).collect();
        o.put(&corners);
    } else {
        o.put(&m.corner_verts);
        o.put(&m.edges);
        o.put(&m.corner_edges);
        o.put(&m.face_offsets);
        o.put(&m.tri_corners);
        o.put(&m.tri_faces);
    }
    o.put(&m.deform_offsets);
    o.put(&m.deform_groups);
    o.put(&m.deform_weights);
    let (first, others) = m.shape_key_positions.split_at(m.positions.len().min(m.shape_key_positions.len()));
    let (mut counts, mut at, mut to) = (Vec::<u32>::new(), Vec::<u32>::new(), Vec::<[f32; 3]>::new());
    for block in others.chunks(first.len().max(1)) {
        let before = at.len();
        for (v, (p, q)) in block.iter().zip(first).enumerate() {
            if p.map(f32::to_bits) != q.map(f32::to_bits) {
                at.push(v as u32);
                to.push(*p);
            }
        }
        counts.push((at.len() - before) as u32);
    }
    o.put(first);
    o.put(&counts);
    o.put(&at);
    o.put(&to);
    let mut attributes = Vec::with_capacity(m.attributes.len());
    for a in &m.attributes {
        let kind = match &a.values {
            Numbers::Floats(v) => { o.put(v); 0 }
            Numbers::Colors(v) => { o.put(v); 1 }
            Numbers::Ints(v) => { o.put(v); 2 }
        };
        attributes.push((a.name.clone(), a.domain.clone(), kind));
    }
    // of single bytes: last, so every other array begins on a word
    if !triangles {
        o.put(&bools(&m.sharp_edges));
        o.put(&bools(&m.sharp_faces));
    }
    let head = Head {
        of: of.into(),
        name: m.name.clone(),
        triangles,
        groups: m.vertex_groups.clone(),
        keys: m.shape_keys.clone(),
        attributes,
        uv: m.uv,
        evaluated: m.evaluated,
        sizes: o.sizes,
        at: 0,
        hash: blake3::hash(&o.bytes).to_hex()[..32].to_owned(),
    };
    (head, o.bytes)
}

/// Writes the meshes (by their objects' names) as the file `to`; where the file `last` holds just these, that one gets a
/// second name.
pub fn write(to: &Path, meshes: &[(String, Arc<Mesh>)], last: Option<&Path>) -> Result<()> {
    let mut packed: Vec<(Head, Vec<u8>)> = meshes.par_iter().map(|(n, m)| pack(n, m)).collect();
    packed.sort_by(|a, b| a.0.of.cmp(&b.0.of));
    let mut at = 0;
    for (h, b) in &mut packed {
        h.at = at;
        at = (at + b.len()).next_multiple_of(PAGE);
    }
    let mut head = serde_json::to_vec(&packed.iter().map(|p| &p.0).collect::<Vec<_>>())?;
    head.resize((16 + head.len()).next_multiple_of(PAGE) - 16, b' ');
    let start = [MAGIC.as_slice(), &(head.len() as u64).to_le_bytes(), &head].concat();
    if let Some(last) = last
        && let Ok(old) = map(last)
        && old.len() == start.len() + at
        && old.starts_with(&start)
        && fs::hard_link(last, to).is_ok()
    {
        return Ok(());
    }
    let put = || -> std::io::Result<()> {
        let mut f = BufWriter::with_capacity(1 << 20, fs::File::create(to)?);
        f.write_all(&start)?;
        for (_, b) in &packed {
            f.write_all(b)?;
            f.write_all(&[0; PAGE][..b.len().next_multiple_of(PAGE) - b.len()])?;
        }
        f.into_inner().map_err(|e| e.into_error())?;
        Ok(())
    };
    put().with_context(|| to.display().to_string())
}

fn map(at: &Path) -> Result<memmap2::Mmap> {
    let f = fs::File::open(at)?;
    // SAFETY: written once, then only read or replaced whole
    Ok(unsafe { memmap2::Mmap::map(&f)? })
}

struct In<'a> {
    bytes: &'a [u8],
    sizes: std::slice::Iter<'a, usize>,
}

impl In<'_> {
    fn get<T: Pod>(&mut self) -> Result<Vec<T>> {
        let n = *self.sizes.next().ok_or_else(|| anyhow!("fewer arrays than a mesh has"))?;
        ensure!(n <= self.bytes.len() && n % size_of::<T>() == 0, "an array past its end");
        let (a, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        Ok(bytemuck::pod_collect_to_vec(a))
    }
}

fn unpack(h: Head, bytes: &[u8]) -> Result<(String, Arc<Mesh>)> {
    let sizes = h.sizes.clone();
    let mut i = In { bytes: bytes.get(h.at..).ok_or_else(|| anyhow!("a mesh past the file's end"))?, sizes: sizes.iter() };
    let mut m = Mesh {
        object: h.of.clone(),
        name: h.name,
        positions: i.get()?,
        corner_verts: i.get()?,
        normals_domain: NormalsDomain::Face,
        vertex_groups: h.groups,
        shape_keys: h.keys,
        uv: h.uv,
        evaluated: h.evaluated,
        ..Mesh::default()
    };
    if h.triangles {
        let n = m.corner_verts.len() as u32;
        m.tri_corners = (0..n / 3).map(|t| [3 * t, 3 * t + 1, 3 * t + 2]).collect();
        m.face_offsets = (0..=n / 3).map(|t| 3 * t).collect();
    } else {
        (m.edges, m.corner_edges, m.face_offsets) = (i.get()?, i.get()?, i.get()?);
        (m.tri_corners, m.tri_faces) = (i.get()?, i.get()?);
    }
    (m.deform_offsets, m.deform_groups, m.deform_weights) = (i.get()?, i.get()?, i.get()?);
    let first: Vec<[f32; 3]> = i.get()?;
    let (counts, at, to): (Vec<u32>, Vec<u32>, Vec<[f32; 3]>) = (i.get()?, i.get()?, i.get()?);
    let mut keys = Vec::with_capacity(first.len() * (counts.len() + 1));
    keys.extend_from_slice(&first);
    let mut moved = at.iter().zip(&to);
    for n in counts {
        let block = keys.len();
        keys.extend_from_slice(&first);
        for (&v, p) in moved.by_ref().take(n as usize) {
            *keys.get_mut(block + v as usize).ok_or_else(|| anyhow!("a shape key moves a vertex past the last"))? = *p;
        }
    }
    m.shape_key_positions = Arc::new(keys);
    m.attributes = h.attributes.into_iter().map(|(name, domain, kind)| Ok(Attribute { name, domain, values: match kind {
        0 => Numbers::Floats(i.get()?),
        1 => Numbers::Colors(i.get()?),
        _ => Numbers::Ints(i.get()?),
    } })).collect::<Result<_>>()?;
    if !h.triangles {
        let bools = |v: Vec<u8>| v.into_iter().map(|b| b != 0).collect();
        m.sharp_edges = bools(i.get()?);
        m.sharp_faces = bools(i.get()?);
    }
    Ok((h.of, Arc::new(m)))
}

/// The meshes `wanted` (by their objects' names) of the file `at`; none when there is no file.
pub fn read(at: &Path, wanted: &(dyn Fn(&str) -> bool + Sync)) -> Result<HashMap<String, Arc<Mesh>>> {
    if !at.is_file() {
        return Ok(HashMap::new());
    }
    let read = || -> Result<_> {
        let b = map(at)?;
        ensure!(b.len() >= 16 && b.starts_with(MAGIC), "not a file of forms");
        let n = u64::from_le_bytes(b[8..16].try_into()?) as usize;
        let (head, arrays) = b[16..].split_at_checked(n).ok_or_else(|| anyhow!("cut short"))?;
        let heads: Vec<Head> = serde_json::from_slice(head)?;
        heads.into_par_iter().filter(|h| wanted(&h.of)).map(|h| unpack(h, arrays)).collect()
    };
    read().with_context(|| at.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_search_reads_comes_back() {
        let quad = Mesh {
            object: "a".into(),
            name: "m".into(),
            positions: vec![[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, -0.0, 8.0], [9.0, 1.0, 1.0]],
            corner_verts: vec![0, 1, 2, 3],
            face_offsets: vec![0, 4],
            tri_corners: vec![[0, 1, 2], [0, 2, 3]],
            tri_faces: vec![0, 0],
            sharp_edges: vec![true, false, true, false],
            vertex_groups: vec!["g".into()],
            deform_offsets: vec![0, 1, 1, 1, 1],
            deform_groups: vec![0],
            deform_weights: vec![0.5],
            shape_keys: Some(vec!["Basis".into(), "up".into(), "down".into()]),
            shape_key_positions: Arc::new([[[0.0; 3]; 4], [[0.0; 3], [0.0; 3], [0.0, 0.0, 1.0], [0.0; 3]], [[-0.0; 3], [0.0; 3], [0.0; 3], [2.0; 3]]].concat()),
            attributes: vec![Attribute { name: "a".into(), domain: "POINT".into(), values: Numbers::Ints(vec![7, -8, 9, 1]) }],
            ..Mesh::default()
        };
        let still = Mesh { corner_verts: vec![3, 1, 2, 0], deform_offsets: Vec::new(), deform_groups: Vec::new(), deform_weights: Vec::new(), shape_keys: None,
                           shape_key_positions: Arc::default(), ..quad.clone() };
        let at = std::env::temp_dir().join(format!("mk-bake-forms-{}", std::process::id()));
        let all = [("b".to_owned(), Arc::new(still)), ("a".to_owned(), Arc::new(quad.clone()))];
        let again = at.with_extension("again");
        write(&at, &all, None).unwrap();
        write(&again, &all, Some(&at)).unwrap();
        assert_eq!(fs::metadata(&at).unwrap().modified().unwrap(), fs::metadata(&again).unwrap().modified().unwrap(), "the same meshes are not written again");
        fs::remove_file(&at).unwrap();
        let got = read(&again, &|_| true).unwrap();
        fs::remove_file(&again).unwrap();
        assert_eq!(format!("{:?}", got["a"]), format!("{:?}", Mesh { normals_domain: NormalsDomain::Face, ..quad }));
        let b = &got["b"];
        let tris: Vec<[u32; 3]> = b.tri_corners.iter().map(|t| t.map(|c| b.corner_verts[c as usize])).collect();
        assert_eq!(tris, [[3, 1, 2], [3, 2, 0]]);
    }
}
