//! PMX 2.0 / 2.1 files, read and written (`pmx_io`; grade A: a file read and written again is the same
//! bytes the Python writes, and the messages of a bad file or model are the Python's).
//!
//! - Values are carried as the file stores them: PMX space (MMD units, Y up, left-handed), radians, `f32`.
//! - Indices point into the lists of the same model; -1 means none. Faces are one flat list, 3 indices a triangle, in
//!   the order of the materials (`Material::index_count` consecutive indices each), clockwise in MMD's space.
//! - Vertices are columns (`Vertices`): `bones` and `weights` are four wide, the entries past the kind's own count
//!   being -1 and 0. BDEF2 and SDEF store one weight; the second is `1 - w`.
//! - Index sizes (1, 2 or 4 bytes) are the smallest that fit when written: vertex indices are unsigned in 1 and 2 bytes,
//!   every other index is signed. The reader takes any combination.
//! - Soft bodies (PMX 2.1) are not supported: an empty section is written, one with bodies is an `Err`.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;

/// How a vertex follows its bones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Bdef1 = 0,
    Bdef2 = 1,
    Bdef4 = 2,
    Sdef = 3,
    Qdef = 4,
}

impl Kind {
    /// The bones a vertex of this kind names.
    pub fn bones(self) -> usize {
        [1, 2, 4, 2, 4][self as usize]
    }

    fn of(code: u8) -> Option<Kind> {
        Some(match code {
            0 => Kind::Bdef1,
            1 => Kind::Bdef2,
            2 => Kind::Bdef4,
            3 => Kind::Sdef,
            4 => Kind::Qdef,
            _ => return None,
        })
    }

    /// Bytes of a vertex of this kind past its position, normal and UVs, for bone indices of `bone` bytes.
    fn tail(self, bone: usize) -> usize {
        let weights = [0, 4, 16, 4 + 36, 16][self as usize];
        1 + self.bones() * bone + weights + 4
    }
}

/// The vertices, a column a field. `add_uv` holds `Model::add_uv_count` rows a vertex; `sdef` names its vertices
/// (ascending), each with C, R0 and R1.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vertices {
    pub pos: Vec<[f32; 3]>,
    pub normal: Vec<[f32; 3]>,
    pub uv: Vec<[f32; 2]>,
    pub add_uv: Vec<[f32; 4]>,
    pub kind: Vec<Kind>,
    pub bones: Vec<[i32; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub sdef: Vec<(u32, [[f32; 3]; 3])>,
    pub edge_scale: Vec<f32>,
}

impl Vertices {
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
}

/// One material. `toon` is a shared toon's number (0 to 9) with `toon_shared`, else a texture index.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub name_en: String,
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub shininess: f32,
    pub ambient: [f32; 3],
    pub double_sided: bool,
    pub ground_shadow: bool,
    pub self_shadow_map: bool,
    pub self_shadow: bool,
    pub edge: bool,
    pub vertex_color: bool,
    pub point_draw: bool,
    pub line_draw: bool,
    pub edge_color: [f32; 4],
    pub edge_size: f32,
    pub texture: i32,
    pub sphere_texture: i32,
    /// 0 none, 1 multiply, 2 add, 3 sub-texture.
    pub sphere_mode: u8,
    pub toon_shared: bool,
    pub toon: i32,
    pub memo: String,
    /// Face indices (3 a triangle) this material owns.
    pub index_count: usize,
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: String::new(),
            name_en: String::new(),
            diffuse: [1.0; 4],
            specular: [0.0; 3],
            shininess: 5.0,
            ambient: [0.5; 3],
            double_sided: false,
            ground_shadow: true,
            self_shadow_map: true,
            self_shadow: true,
            edge: true,
            vertex_color: false,
            point_draw: false,
            line_draw: false,
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_size: 1.0,
            texture: -1,
            sphere_texture: -1,
            sphere_mode: 0,
            toon_shared: false,
            toon: -1,
            memo: String::new(),
            index_count: 0,
        }
    }
}

/// A link of an IK chain, with its angle limits (lower, upper) in radians when it has any.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IkLink {
    pub bone: i32,
    pub limit: Option<([f32; 3], [f32; 3])>,
}

/// IK of a bone: the first link is the one next to the effector `target`; `angle` limits one iteration (radians).
#[derive(Clone, Debug, PartialEq)]
pub struct Ik {
    pub target: i32,
    pub loops: i32,
    pub angle: f32,
    pub links: Vec<IkLink>,
}

/// Where a bone's tail is: another bone (-1: none) or an offset from its own head.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tail {
    Bone(i32),
    Offset([f32; 3]),
}

/// What a bone takes of another bone's turn or move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grant {
    pub rotate: bool,
    pub shift: bool,
    pub parent: i32,
    pub ratio: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bone {
    pub name: String,
    pub name_en: String,
    pub pos: [f32; 3],
    pub parent: i32,
    /// The transform order.
    pub layer: i32,
    pub tail: Tail,
    pub rotatable: bool,
    pub movable: bool,
    pub visible: bool,
    pub controllable: bool,
    pub grant: Option<Grant>,
    pub fixed_axis: Option<[f32; 3]>,
    /// The local X and Z axes.
    pub local_axes: Option<([f32; 3], [f32; 3])>,
    pub after_physics: bool,
    pub ext_parent: Option<i32>,
    pub ik: Option<Ik>,
}

impl Default for Bone {
    fn default() -> Self {
        Bone {
            name: String::new(),
            name_en: String::new(),
            pos: [0.0; 3],
            parent: -1,
            layer: 0,
            tail: Tail::Bone(-1),
            rotatable: true,
            movable: false,
            visible: true,
            controllable: true,
            grant: None,
            fixed_axis: None,
            local_axes: None,
            after_physics: false,
            ext_parent: None,
            ik: None,
        }
    }
}

/// One entry of a material morph: `index` -1 is every material; `add` adds, else it multiplies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialOffset {
    pub index: i32,
    pub add: bool,
    pub diffuse: [f32; 4],
    pub specular: [f32; 3],
    pub shininess: f32,
    pub ambient: [f32; 3],
    pub edge_color: [f32; 4],
    pub edge_size: f32,
    pub texture: [f32; 4],
    pub sphere: [f32; 4],
    pub toon: [f32; 4],
}

impl MaterialOffset {
    /// An offset that changes nothing.
    pub fn neutral(index: i32, add: bool) -> Self {
        let f = if add { 0.0 } else { 1.0 };
        MaterialOffset {
            index,
            add,
            diffuse: [f; 4],
            specular: [f; 3],
            shininess: f,
            ambient: [f; 3],
            edge_color: [f; 4],
            edge_size: f,
            texture: [f; 4],
            sphere: [f; 4],
            toon: [f; 4],
        }
    }

    fn floats(&self) -> [f32; 28] {
        let mut o = [0.0; 28];
        o[..4].copy_from_slice(&self.diffuse);
        o[4..7].copy_from_slice(&self.specular);
        o[7] = self.shininess;
        o[8..11].copy_from_slice(&self.ambient);
        o[11..15].copy_from_slice(&self.edge_color);
        o[15] = self.edge_size;
        o[16..20].copy_from_slice(&self.texture);
        o[20..24].copy_from_slice(&self.sphere);
        o[24..].copy_from_slice(&self.toon);
        o
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Impulse {
    pub body: i32,
    pub local: bool,
    pub velocity: [f32; 3],
    pub torque: [f32; 3],
}

#[derive(Clone, Debug, PartialEq)]
pub enum Offsets {
    /// (morph, ratio)
    Group(Vec<(i32, f32)>),
    /// (vertex, offset)
    Vertex(Vec<(u32, [f32; 3])>),
    /// (bone, translation, rotation x y z w)
    Bone(Vec<(i32, [f32; 3], [f32; 4])>),
    /// The channel (0: the UV map, 1 to 4: an additional UV) and (vertex, offset).
    Uv(u8, Vec<(u32, [f32; 4])>),
    Material(Vec<MaterialOffset>),
    Flip(Vec<(i32, f32)>),
    Impulse(Vec<Impulse>),
}

impl Offsets {
    pub fn len(&self) -> usize {
        match self {
            Offsets::Group(v) | Offsets::Flip(v) => v.len(),
            Offsets::Vertex(v) => v.len(),
            Offsets::Bone(v) => v.len(),
            Offsets::Uv(_, v) => v.len(),
            Offsets::Material(v) => v.len(),
            Offsets::Impulse(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Offsets::Group(_) => "group",
            Offsets::Vertex(_) => "vertex",
            Offsets::Bone(_) => "bone",
            Offsets::Uv(c, _) => ["uv", "uv1", "uv2", "uv3", "uv4"][*c as usize],
            Offsets::Material(_) => "material",
            Offsets::Flip(_) => "flip",
            Offsets::Impulse(_) => "impulse",
        }
    }

    fn code(&self) -> u8 {
        match self {
            Offsets::Group(_) => 0,
            Offsets::Vertex(_) => 1,
            Offsets::Bone(_) => 2,
            Offsets::Uv(c, _) => 3 + c,
            Offsets::Material(_) => 8,
            Offsets::Flip(_) => 9,
            Offsets::Impulse(_) => 10,
        }
    }
}

/// One morph. `panel`: 0 system, 1 eyebrow, 2 eye, 3 mouth, 4 other.
#[derive(Clone, Debug, PartialEq)]
pub struct Morph {
    pub name: String,
    pub name_en: String,
    pub panel: u8,
    pub offsets: Offsets,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Bone(i32),
    Morph(i32),
}

/// A display frame; the first two (the root bone's, the morphs') are special.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frame {
    pub name: String,
    pub name_en: String,
    pub special: bool,
    pub items: Vec<Item>,
}

/// A rigid body. `shape`: 0 sphere, 1 box, 2 capsule. `mask` bit i: it collides with group i. `mode`: 0 follows the
/// bone, 1 physics, 2 physics and the bone's place.
#[derive(Clone, Debug, PartialEq)]
pub struct Body {
    pub name: String,
    pub name_en: String,
    pub bone: i32,
    pub group: u8,
    pub mask: u16,
    pub shape: u8,
    pub size: [f32; 3],
    pub pos: [f32; 3],
    pub rot: [f32; 3],
    pub mass: f32,
    pub linear_damping: f32,
    pub angular_damping: f32,
    pub restitution: f32,
    pub friction: f32,
    pub mode: u8,
}

impl Default for Body {
    fn default() -> Self {
        Body {
            name: String::new(),
            name_en: String::new(),
            bone: -1,
            group: 0,
            mask: 0xFFFF,
            shape: 0,
            size: [0.0; 3],
            pos: [0.0; 3],
            rot: [0.0; 3],
            mass: 1.0,
            linear_damping: 0.5,
            angular_damping: 0.5,
            restitution: 0.0,
            friction: 0.5,
            mode: 0,
        }
    }
}

/// A joint of two rigid bodies. `kind` 0 is the spring 6DOF joint, the only one of PMX 2.0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joint {
    pub name: String,
    pub name_en: String,
    pub kind: u8,
    pub body_a: i32,
    pub body_b: i32,
    pub pos: [f32; 3],
    pub rot: [f32; 3],
    pub move_lo: [f32; 3],
    pub move_hi: [f32; 3],
    pub rot_lo: [f32; 3],
    pub rot_hi: [f32; 3],
    pub spring_move: [f32; 3],
    pub spring_rot: [f32; 3],
}

/// A whole PMX file.
#[derive(Clone, Debug, PartialEq)]
pub struct Model {
    pub name: String,
    pub name_en: String,
    pub comment: String,
    pub comment_en: String,
    /// Version 2.1 (else 2.0).
    pub v21: bool,
    /// Texts are UTF-8 (else UTF-16LE).
    pub utf8: bool,
    pub add_uv_count: usize,
    pub vertices: Vertices,
    pub faces: Vec<u32>,
    pub textures: Vec<String>,
    pub materials: Vec<Material>,
    pub bones: Vec<Bone>,
    pub morphs: Vec<Morph>,
    pub frames: Vec<Frame>,
    pub bodies: Vec<Body>,
    pub joints: Vec<Joint>,
}

impl Default for Model {
    fn default() -> Self {
        Model {
            name: String::new(),
            name_en: String::new(),
            comment: String::new(),
            comment_en: String::new(),
            v21: false,
            utf8: false,
            add_uv_count: 0,
            vertices: Vertices::default(),
            faces: Vec::new(),
            textures: Vec::new(),
            materials: Vec::new(),
            bones: Vec::new(),
            morphs: Vec::new(),
            frames: Vec::new(),
            bodies: Vec::new(),
            joints: Vec::new(),
        }
    }
}

/// Python's `repr` of a text, as the messages show a name.
fn repr(s: &str) -> String {
    let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut o = String::with_capacity(s.len() + 2);
    o.push(q);
    for c in s.chars() {
        match c {
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if c == q => {
                o.push('\\');
                o.push(c)
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => o.push_str(&format!("\\x{:02x}", c as u32)),
            '\u{3000}' => o.push_str("\\u3000"),
            c => o.push(c),
        }
    }
    o.push(q);
    o
}

// ============================================================================================================= reader

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
    utf8: bool,
    /// Index sizes: vertex, texture, material, bone, morph, body.
    sizes: [usize; 6],
}

const TEX: usize = 1;
const MAT: usize = 2;
const BONE: usize = 3;
const MORPH: usize = 4;
const BODY: usize = 5;

/// `N` little-endian floats at byte `p`; the caller has checked the range.
#[inline]
fn floats<const N: usize>(d: &[u8], p: usize) -> [f32; N] {
    let b = &d[p..p + 4 * N];
    std::array::from_fn(|i| f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]))
}

#[inline]
fn signed(d: &[u8], p: usize, size: usize) -> i32 {
    match size {
        1 => d[p] as i8 as i32,
        2 => i16::from_le_bytes([d[p], d[p + 1]]) as i32,
        _ => i32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]),
    }
}

#[inline]
fn vertex_index(d: &[u8], p: usize, size: usize) -> u32 {
    match size {
        1 => d[p] as u32,
        2 => u16::from_le_bytes([d[p], d[p + 1]]) as u32,
        _ => u32::from_le_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]),
    }
}

impl<'a> Reader<'a> {
    fn need(&self, n: usize) -> Result<()> {
        ensure!(
            n <= self.d.len().saturating_sub(self.p),
            "truncated or corrupt PMX data near byte {}: {n} more bytes expected",
            self.p
        );
        Ok(())
    }

    fn u8(&mut self) -> Result<u8> {
        self.need(1)?;
        self.p += 1;
        Ok(self.d[self.p - 1])
    }

    fn u16(&mut self) -> Result<u16> {
        self.need(2)?;
        self.p += 2;
        Ok(u16::from_le_bytes([self.d[self.p - 2], self.d[self.p - 1]]))
    }

    fn i32(&mut self) -> Result<i32> {
        self.need(4)?;
        self.p += 4;
        Ok(signed(self.d, self.p - 4, 4))
    }

    fn f<const N: usize>(&mut self) -> Result<[f32; N]> {
        self.need(4 * N)?;
        self.p += 4 * N;
        Ok(floats(self.d, self.p - 4 * N))
    }

    fn f1(&mut self) -> Result<f32> {
        Ok(self.f::<1>()?[0])
    }

    fn index(&mut self, which: usize) -> Result<i32> {
        let size = self.sizes[which];
        self.need(size)?;
        self.p += size;
        Ok(signed(self.d, self.p - size, size))
    }

    /// An item count; one the remaining bytes cannot hold is corrupt.
    fn count(&mut self, item_min: usize) -> Result<usize> {
        let at = self.p;
        let n = self.i32()?;
        ensure!(
            n >= 0 && n as usize * item_min <= self.d.len() - self.p,
            "corrupt PMX data: implausible item count {n} at byte {at}"
        );
        Ok(n as usize)
    }

    fn text(&mut self) -> Result<String> {
        let at = self.p;
        let n = self.i32()?;
        ensure!(
            n >= 0 && n as usize <= self.d.len() - self.p,
            "corrupt PMX data: bad text length {n} at byte {at}"
        );
        let b = &self.d[self.p..self.p + n as usize];
        self.p += n as usize;
        Ok(if self.utf8 {
            String::from_utf8_lossy(b).into_owned()
        } else {
            let units = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]));
            let mut s: String = char::decode_utf16(units).map(|r| r.unwrap_or('\u{fffd}')).collect();
            if b.len() % 2 == 1 {
                s.push('\u{fffd}');
            }
            s
        })
    }

    /// A list's length inside an item, checked against the bytes left.
    fn sub_count(&mut self, what: impl FnOnce(i32) -> String) -> Result<usize> {
        let n = self.i32()?;
        if n < 0 || n as usize > self.d.len() - self.p {
            bail!("corrupt PMX data: {}", what(n));
        }
        Ok(n as usize)
    }
}

/// Columns of `n` rows filled in parallel blocks from `row`.
fn vertices(r: &mut Reader, n: usize, nuv: usize) -> Result<Vertices> {
    let d = r.d;
    let pre = 32 + 16 * nuv;
    let bsize = r.sizes[BONE];
    let mut starts = Vec::with_capacity(n);
    let mut p = r.p;
    let mut bad = None;
    for i in 0..n {
        starts.push(p);
        let Some(&code) = d.get(p + pre) else { bail!("truncated PMX data in the vertex section") };
        match Kind::of(code) {
            Some(k) => p += pre + k.tail(bsize),
            None => {
                bad = Some((i, code));
                break;
            }
        }
    }
    if let Some((i, code)) = bad {
        bail!("corrupt PMX data: vertex {i} has unknown weight type {code}");
    }
    ensure!(p <= d.len(), "truncated PMX data in the vertex section");
    r.p = p;
    let mut v = Vertices {
        pos: vec![[0.0; 3]; n],
        normal: vec![[0.0; 3]; n],
        uv: vec![[0.0; 2]; n],
        add_uv: vec![[0.0; 4]; n * nuv],
        kind: vec![Kind::Bdef1; n],
        bones: vec![[-1; 4]; n],
        weights: vec![[0.0; 4]; n],
        sdef: Vec::new(),
        edge_scale: vec![0.0; n],
    };
    const BLOCK: usize = 8192;
    let mut add_blocks: Vec<&mut [[f32; 4]]> = v.add_uv.chunks_mut((BLOCK * nuv).max(1)).collect();
    add_blocks.resize_with(n.div_ceil(BLOCK), Default::default);
    let sdef: Vec<Vec<(u32, [[f32; 3]; 3])>> = (
        starts.par_chunks(BLOCK),
        (v.pos.par_chunks_mut(BLOCK), v.normal.par_chunks_mut(BLOCK), v.uv.par_chunks_mut(BLOCK)),
        add_blocks.into_par_iter(),
        (v.kind.par_chunks_mut(BLOCK), v.bones.par_chunks_mut(BLOCK), v.weights.par_chunks_mut(BLOCK)),
        v.edge_scale.par_chunks_mut(BLOCK),
    )
        .into_par_iter()
        .enumerate()
        .map(|(b, (starts, (pos, normal, uv), add, (kind, bones, weights), edge))| {
            let mut sdef = Vec::new();
            for (i, &s) in starts.iter().enumerate() {
                pos[i] = floats(d, s);
                normal[i] = floats(d, s + 12);
                uv[i] = floats(d, s + 24);
                for k in 0..nuv {
                    add[i * nuv + k] = floats(d, s + 32 + 16 * k);
                }
                let k = Kind::of(d[s + pre]).unwrap_or(Kind::Bdef1);
                kind[i] = k;
                let mut q = s + pre + 1;
                for slot in bones[i].iter_mut().take(k.bones()) {
                    *slot = signed(d, q, bsize);
                    q += bsize;
                }
                match k {
                    Kind::Bdef1 => weights[i][0] = 1.0,
                    Kind::Bdef2 | Kind::Sdef => {
                        let w = floats::<1>(d, q)[0];
                        weights[i] = [w, 1.0 - w, 0.0, 0.0];
                        q += 4;
                        if k == Kind::Sdef {
                            let c = [floats(d, q), floats(d, q + 12), floats(d, q + 24)];
                            sdef.push(((b * BLOCK + i) as u32, c));
                            q += 36;
                        }
                    }
                    Kind::Bdef4 | Kind::Qdef => {
                        weights[i] = floats(d, q);
                        q += 16;
                    }
                }
                edge[i] = floats::<1>(d, q)[0];
            }
            sdef
        })
        .collect();
    v.sdef = sdef.concat();
    Ok(v)
}

fn read_offsets(r: &mut Reader, code: u8, n: usize, name: &str) -> Result<Offsets> {
    let vsize = r.sizes[0];
    fn rows<const N: usize>(r: &mut Reader, n: usize, vsize: usize) -> Result<Vec<(u32, [f32; N])>> {
        let item = vsize + 4 * N;
        ensure!(n * item <= r.d.len() - r.p, "truncated PMX data in a morph");
        let (d, p) = (r.d, r.p);
        r.p += n * item;
        Ok((0..n).map(|i| p + i * item).map(|q| (vertex_index(d, q, vsize), floats(d, q + vsize))).collect())
    }
    Ok(match code {
        0 | 9 => {
            let v = (0..n).map(|_| Ok((r.index(MORPH)?, r.f1()?))).collect::<Result<_>>()?;
            if code == 0 { Offsets::Group(v) } else { Offsets::Flip(v) }
        }
        1 => Offsets::Vertex(rows::<3>(r, n, vsize)?),
        2 => Offsets::Bone((0..n).map(|_| Ok((r.index(BONE)?, r.f()?, r.f()?))).collect::<Result<_>>()?),
        3..=7 => Offsets::Uv(code - 3, rows::<4>(r, n, vsize)?),
        8 => Offsets::Material(
            (0..n)
                .map(|_| {
                    Ok(MaterialOffset {
                        index: r.index(MAT)?,
                        add: r.u8()? != 0,
                        diffuse: r.f()?,
                        specular: r.f()?,
                        shininess: r.f1()?,
                        ambient: r.f()?,
                        edge_color: r.f()?,
                        edge_size: r.f1()?,
                        texture: r.f()?,
                        sphere: r.f()?,
                        toon: r.f()?,
                    })
                })
                .collect::<Result<_>>()?,
        ),
        10 => Offsets::Impulse(
            (0..n)
                .map(|_| Ok(Impulse { body: r.index(BODY)?, local: r.u8()? != 0, velocity: r.f()?, torque: r.f()? }))
                .collect::<Result<_>>()?,
        ),
        _ => bail!("corrupt PMX data: unknown morph type {code} in morph {}", repr(name)),
    })
}

fn read_bone(r: &mut Reader) -> Result<Bone> {
    let (name, name_en) = (r.text()?, r.text()?);
    let pos = r.f()?;
    let parent = r.index(BONE)?;
    let layer = r.i32()?;
    let flags = r.u16()?;
    let on = |bit: u16| flags & bit != 0;
    let tail = if on(0x0001) { Tail::Bone(r.index(BONE)?) } else { Tail::Offset(r.f()?) };
    let grant = if on(0x0300) {
        Some(Grant { rotate: on(0x0100), shift: on(0x0200), parent: r.index(BONE)?, ratio: r.f1()? })
    } else {
        None
    };
    let fixed_axis = if on(0x0400) { Some(r.f()?) } else { None };
    let local_axes = if on(0x0800) { Some((r.f()?, r.f()?)) } else { None };
    let ext_parent = if on(0x2000) { Some(r.i32()?) } else { None };
    let ik = if on(0x0020) {
        let target = r.index(BONE)?;
        let loops = r.i32()?;
        let angle = r.f1()?;
        let n = r.sub_count(|n| format!("bone {} has {n} IK links", repr(&name)))?;
        let mut links = Vec::with_capacity(n);
        for _ in 0..n {
            let bone = r.index(BONE)?;
            let limit = if r.u8()? != 0 { Some((r.f()?, r.f()?)) } else { None };
            links.push(IkLink { bone, limit });
        }
        Some(Ik { target, loops, angle, links })
    } else {
        None
    };
    Ok(Bone {
        name,
        name_en,
        pos,
        parent,
        layer,
        tail,
        rotatable: on(0x0002),
        movable: on(0x0004),
        visible: on(0x0008),
        controllable: on(0x0010),
        grant,
        fixed_axis,
        local_axes,
        after_physics: on(0x1000),
        ext_parent,
        ik,
    })
}

fn read_material(r: &mut Reader, v21: bool) -> Result<Material> {
    let (name, name_en) = (r.text()?, r.text()?);
    let (diffuse, specular, shininess, ambient) = (r.f()?, r.f()?, r.f1()?, r.f()?);
    let flags = r.u8()?;
    let on = |bit: u8| flags & bit != 0;
    let (edge_color, edge_size) = (r.f()?, r.f1()?);
    let (texture, sphere_texture) = (r.index(TEX)?, r.index(TEX)?);
    let (sphere_mode, shared) = (r.u8()?, r.u8()?);
    ensure!(shared <= 1, "corrupt PMX data: toon flag {shared} of material {}", repr(&name));
    let toon = if shared == 1 { r.u8()? as i8 as i32 } else { r.index(TEX)? };
    let memo = r.text()?;
    let count = r.i32()?;
    ensure!(count >= 0, "corrupt PMX data: material {} has {count} face indices", repr(&name));
    Ok(Material {
        name,
        name_en,
        diffuse,
        specular,
        shininess,
        ambient,
        double_sided: on(1),
        ground_shadow: on(2),
        self_shadow_map: on(4),
        self_shadow: on(8),
        edge: on(16),
        vertex_color: v21 && on(32),
        point_draw: v21 && on(64),
        line_draw: v21 && on(128),
        edge_color,
        edge_size,
        texture,
        sphere_texture,
        sphere_mode,
        toon_shared: shared == 1,
        toon,
        memo,
        index_count: count as usize,
    })
}

fn list<T>(r: &mut Reader, item_min: usize, mut item: impl FnMut(&mut Reader) -> Result<T>) -> Result<Vec<T>> {
    let n = r.count(item_min)?;
    (0..n).map(|_| item(r)).collect()
}

/// A PMX 2.0 / 2.1 file's bytes as a model.
pub fn from_bytes(data: &[u8]) -> Result<Model> {
    ensure!(data.len() >= 9 && &data[..3] == b"PMX", "not a PMX file (bad signature)");
    let mut r = Reader { d: data, p: 4, utf8: false, sizes: [1; 6] };
    let version = r.f1()?;
    let v21 = match (version as f64 * 100.0).round() {
        200.0 => false,
        210.0 => true,
        _ => bail!("unsupported PMX version {version:?}; this module reads and writes 2.0 and 2.1"),
    };
    let n = r.u8()? as usize;
    ensure!(n >= 8, "corrupt PMX header: {n} global values, expected at least 8");
    r.need(n)?;
    let g = &data[r.p..r.p + 8];
    r.p += n; // more values than 8 are a future version's
    ensure!(g[0] <= 1, "corrupt PMX header: unknown text encoding id {}", g[0]);
    r.utf8 = g[0] == 1;
    for (to, &size) in r.sizes.iter_mut().zip(&g[2..]) {
        ensure!(matches!(size, 1 | 2 | 4), "corrupt PMX header: index size {size} (expected 1, 2 or 4)");
        *to = size as usize;
    }
    let nuv = g[1] as usize;
    ensure!(nuv <= 4, "corrupt PMX header: {nuv} additional UVs (maximum 4)");
    let mut m = Model { v21, utf8: r.utf8, add_uv_count: nuv, ..Model::default() };
    m.name = r.text()?;
    m.name_en = r.text()?;
    m.comment = r.text()?;
    m.comment_en = r.text()?;
    let nv = r.count(32 + 16 * nuv + 1 + r.sizes[BONE] + 4)?;
    m.vertices = vertices(&mut r, nv, nuv)?;
    let vsize = r.sizes[0];
    let nf = r.count(vsize)?;
    let faces = &data[r.p..r.p + nf * vsize];
    m.faces = match vsize {
        1 => faces.iter().map(|&x| x as u32).collect(),
        2 => faces.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u32).collect(),
        _ => faces.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
    };
    r.p += nf * vsize;
    m.textures = list(&mut r, 4, |r| r.text())?;
    m.materials = list(&mut r, 60, |r| read_material(r, v21))?;
    m.bones = list(&mut r, 24, read_bone)?;
    m.morphs = list(&mut r, 14, |r| {
        let (name, name_en) = (r.text()?, r.text()?);
        let (panel, code) = (r.u8()?, r.u8()?);
        ensure!(code <= 10, "corrupt PMX data: unknown morph type {code} in morph {}", repr(&name));
        let n = r.sub_count(|n| format!("morph {} has {n} offsets", repr(&name)))?;
        let offsets = read_offsets(r, code, n, &name)?;
        Ok(Morph { name, name_en, panel, offsets })
    })?;
    m.frames = list(&mut r, 9, |r| {
        let (name, name_en) = (r.text()?, r.text()?);
        let special = r.u8()? != 0;
        let n = r.sub_count(|n| format!("frame {} has {n} items", repr(&name)))?;
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            items.push(match r.u8()? {
                0 => Item::Bone(r.index(BONE)?),
                1 => Item::Morph(r.index(MORPH)?),
                kind => bail!("corrupt PMX data: frame {} has an item of kind {kind}", repr(&name)),
            });
        }
        Ok(Frame { name, name_en, special, items })
    })?;
    m.bodies = list(&mut r, 60, |r| {
        Ok(Body {
            name: r.text()?,
            name_en: r.text()?,
            bone: r.index(BONE)?,
            group: r.u8()?,
            mask: r.u16()?,
            shape: r.u8()?,
            size: r.f()?,
            pos: r.f()?,
            rot: r.f()?,
            mass: r.f1()?,
            linear_damping: r.f1()?,
            angular_damping: r.f1()?,
            restitution: r.f1()?,
            friction: r.f1()?,
            mode: r.u8()?,
        })
    })?;
    m.joints = list(&mut r, 60, |r| {
        Ok(Joint {
            name: r.text()?,
            name_en: r.text()?,
            kind: r.u8()?,
            body_a: r.index(BODY)?,
            body_b: r.index(BODY)?,
            pos: r.f()?,
            rot: r.f()?,
            move_lo: r.f()?,
            move_hi: r.f()?,
            rot_lo: r.f()?,
            rot_hi: r.f()?,
            spring_move: r.f()?,
            spring_rot: r.f()?,
        })
    })?;
    if v21 && data.len() - r.p >= 4 && r.i32()? != 0 {
        bail!("PMX 2.1 soft bodies are not supported");
    }
    Ok(m)
}

/// The PMX file at `path`.
pub fn read(path: impl AsRef<Path>) -> Result<Model> {
    let path = path.as_ref();
    let data = mk_base::reads::read(path).with_context(|| format!("{}", path.display()))?;
    from_bytes(&data).with_context(|| format!("{}", path.display()))
}

// ========================================================================================================= validation

fn index(w: &str, what: &str, v: i32, noun: &str, count: usize, none_ok: bool) -> Result<()> {
    ensure!(
        v >= if none_ok { -1 } else { 0 } && (v as i64) < count as i64,
        "{w}: {what} {v} is not a valid {noun} index (the model has {count} {noun}s{})",
        if none_ok { ", -1 = none" } else { "" }
    );
    Ok(())
}

fn finite(w: &str, what: &str, v: &[f32]) -> Result<()> {
    if v.iter().all(|x| x.is_finite()) {
        return Ok(());
    }
    if let [x] = v {
        bail!("{w}: {what} must be a finite number, got {x}");
    }
    bail!("{w}: {what} must be {} finite numbers, got {v:?}", v.len())
}

fn in_range(w: &str, what: &str, v: i64, lo: i64, hi: i64) -> Result<()> {
    ensure!((lo..=hi).contains(&v), "{w}: {what} {v} out of range {lo}..{hi}");
    Ok(())
}

fn column<const N: usize>(rows: &[[f32; N]], what: &str, per: usize) -> Result<()> {
    if let Some(i) = rows.iter().position(|r| !r.iter().all(|x| x.is_finite())) {
        let sub = if per > 1 { format!(" {}", i % per) } else { String::new() };
        bail!("vertex {}: {what}{sub} is not finite ({:?})", i / per, rows[i]);
    }
    Ok(())
}

impl Model {
    /// `Err` (naming the entity and the problem) unless the model can be written as PMX. `special_frames` asks for
    /// exactly two special display frames, first.
    pub fn validate(&self, special_frames: bool) -> Result<()> {
        let ver = if self.v21 { "2.1" } else { "2.0" };
        in_range("model", "add_uv_count", self.add_uv_count as i64, 0, 4)?;
        let v = &self.vertices;
        let (nv, nb) = (v.len(), self.bones.len());
        let (nt, nmat, nmo, nbody) = (self.textures.len(), self.materials.len(), self.morphs.len(), self.bodies.len());
        ensure!(
            [v.normal.len(), v.uv.len(), v.kind.len(), v.bones.len(), v.weights.len(), v.edge_scale.len()] == [nv; 6]
                && v.add_uv.len() == nv * self.add_uv_count,
            "vertex columns are not of one length"
        );
        column(&v.pos, "pos", 1)?;
        column(&v.normal, "normal", 1)?;
        column(&v.uv, "uv", 1)?;
        column(&v.add_uv, "additional uv", self.add_uv_count.max(1))?;
        if let Some(i) = v.edge_scale.iter().position(|x| !x.is_finite()) {
            bail!("vertex {i}: edge_scale is not finite");
        }
        for (i, (k, (bones, weights))) in v.kind.iter().zip(v.bones.iter().zip(&v.weights)).enumerate() {
            for (&b, w) in bones.iter().zip(weights).take(k.bones()) {
                ensure!(
                    b >= -1 && (b as i64) < nb as i64,
                    "vertex {i}: bone index {b} is not a valid bone index (the model has {nb} bones, -1 = none)"
                );
                ensure!(w.is_finite(), "vertex {i}: weight is not finite");
            }
            ensure!(
                *k != Kind::Qdef || self.v21,
                "vertex {i}: weight type QDEF needs PMX version 2.1 (the model is {ver})"
            );
        }
        let mut rows = v.sdef.iter();
        for (i, _) in v.kind.iter().enumerate().filter(|(_, k)| **k == Kind::Sdef) {
            match rows.next() {
                Some((at, c)) if *at as usize == i => finite(&format!("vertex {i}"), "sdef", c.as_flattened())?,
                _ => bail!("vertex {i}: SDEF needs sdef = (C, R0, R1), three 3-tuples"),
            }
        }
        if let Some((i, _)) = rows.next() {
            bail!("vertex {i}: sdef data given but its kind is not SDEF; set kind='SDEF'");
        }
        ensure!(
            self.faces.len() % 3 == 0,
            "faces holds {} indices, which is not a multiple of 3",
            self.faces.len()
        );
        if let Some(k) = self.faces.iter().position(|&i| i as usize >= nv) {
            bail!(
                "faces[{k}] (triangle {}): vertex index {} out of range (the model has {nv} vertices)",
                k / 3,
                self.faces[k]
            );
        }

        let mut total = 0;
        for (i, m) in self.materials.iter().enumerate() {
            let w = &format!("material {i} {}", repr(&m.name));
            finite(w, "diffuse", &m.diffuse)?;
            finite(w, "specular", &m.specular)?;
            finite(w, "ambient", &m.ambient)?;
            finite(w, "edge_color", &m.edge_color)?;
            finite(w, "shininess", &[m.shininess])?;
            finite(w, "edge_size", &[m.edge_size])?;
            index(w, "texture", m.texture, "texture", nt, true)?;
            index(w, "sphere_texture", m.sphere_texture, "texture", nt, true)?;
            in_range(w, "sphere_mode", m.sphere_mode as i64, 0, 3)?;
            if m.toon_shared {
                in_range(w, "shared toon number", m.toon as i64, 0, 9)?;
            } else {
                index(w, "toon", m.toon, "texture", nt, true)?;
            }
            ensure!(
                m.index_count % 3 == 0,
                "{w}: index_count {} must be a non-negative multiple of 3",
                m.index_count
            );
            ensure!(
                self.v21 || !(m.vertex_color || m.point_draw || m.line_draw),
                "{w}: vertex_color / point_draw / line_draw need PMX version 2.1"
            );
            total += m.index_count;
        }
        ensure!(
            total == self.faces.len(),
            "material index counts sum to {total} but the model has {} face indices ({nmat} materials)",
            self.faces.len()
        );

        self.validate_bones()?;
        for (i, mo) in self.morphs.iter().enumerate() {
            self.validate_morph(i, mo, ver, [nv, nmo, nb, nmat, nbody])?;
        }

        let mut special = Vec::new();
        for (i, f) in self.frames.iter().enumerate() {
            if f.special {
                special.push(i);
            }
            for (j, item) in f.items.iter().enumerate() {
                let w = &format!("frame {i} {}: item {j}", repr(&f.name));
                match *item {
                    Item::Bone(b) => index(w, "bone", b, "bone", nb, false)?,
                    Item::Morph(b) => index(w, "morph", b, "morph", nmo, false)?,
                }
            }
        }
        ensure!(
            !special_frames || special == [0, 1],
            "expected exactly two special display frames (root bones, morphs) as the first two frames, found special \
             frames at positions {special:?}"
        );

        for (i, b) in self.bodies.iter().enumerate() {
            let w = &format!("rigid body {i} {}", repr(&b.name));
            index(w, "bone", b.bone, "bone", nb, true)?;
            in_range(w, "group", b.group as i64, 0, 15)?;
            in_range(w, "shape", b.shape as i64, 0, 2)?;
            in_range(w, "mode", b.mode as i64, 0, 2)?;
            for (what, x) in [("size", &b.size), ("pos", &b.pos), ("rot", &b.rot)] {
                finite(w, what, x)?;
            }
            for (what, x) in [
                ("mass", b.mass),
                ("linear_damping", b.linear_damping),
                ("angular_damping", b.angular_damping),
                ("restitution", b.restitution),
                ("friction", b.friction),
            ] {
                finite(w, what, &[x])?;
            }
        }
        for (i, j) in self.joints.iter().enumerate() {
            let w = &format!("joint {i} {}", repr(&j.name));
            in_range(w, "kind", j.kind as i64, 0, if self.v21 { 5 } else { 0 })?;
            index(w, "body_a", j.body_a, "rigid body", nbody, true)?;
            index(w, "body_b", j.body_b, "rigid body", nbody, true)?;
            for (what, x) in joint_vectors(j) {
                finite(w, what, x)?;
            }
        }
        Ok(())
    }

    fn validate_bones(&self) -> Result<()> {
        let nb = self.bones.len();
        for (i, b) in self.bones.iter().enumerate() {
            let w = &format!("bone {i} {}", repr(&b.name));
            finite(w, "pos", &b.pos)?;
            index(w, "parent", b.parent, "bone", nb, true)?;
            ensure!(b.parent != i as i32, "{w}: is its own parent");
            match b.tail {
                Tail::Bone(t) => index(w, "tail_bone", t, "bone", nb, true)?,
                Tail::Offset(o) => finite(w, "tail_offset", &o)?,
            }
            if let Some(g) = &b.grant {
                index(w, "grant_parent", g.parent, "bone", nb, false)?;
                ensure!(g.parent != i as i32, "{w}: grants from itself");
                finite(w, "grant_ratio", &[g.ratio])?;
            }
            if let Some(a) = &b.fixed_axis {
                finite(w, "fixed_axis", a)?;
            }
            if let Some((x, z)) = &b.local_axes {
                finite(w, "local_x", x)?;
                finite(w, "local_z", z)?;
            }
            if let Some(ik) = &b.ik {
                index(w, "IK target", ik.target, "bone", nb, false)?;
                finite(w, "IK angle", &[ik.angle])?;
                for (j, l) in ik.links.iter().enumerate() {
                    let lw = &format!("{w}: IK link {j}");
                    index(lw, "bone", l.bone, "bone", nb, false)?;
                    if let Some((lo, hi)) = &l.limit {
                        finite(lw, "lower limit", lo)?;
                        finite(lw, "upper limit", hi)?;
                    }
                }
            }
        }
        let mut state = vec![0u8; nb]; // 0 new, 1 on the current path, 2 done
        let mut path = Vec::new();
        for i in 0..nb {
            let mut j = i as i32;
            while j != -1 && state[j as usize] == 0 {
                state[j as usize] = 1;
                path.push(j as usize);
                j = self.bones[j as usize].parent;
            }
            if j != -1 && state[j as usize] == 1 {
                bail!("bone {j} {}: the parent chain loops back to it", repr(&self.bones[j as usize].name));
            }
            for j in path.drain(..) {
                state[j] = 2;
            }
        }
        Ok(())
    }

    fn validate_morph(&self, i: usize, mo: &Morph, ver: &str, [nv, nmo, nb, nmat, nbody]: [usize; 5]) -> Result<()> {
        let w = &format!("morph {i} {}", repr(&mo.name));
        ensure!(
            mo.offsets.code() < 9 || self.v21,
            "{w}: morph kind '{}' needs PMX version 2.1 (the model is {ver})",
            mo.offsets.kind()
        );
        in_range(w, "panel", mo.panel as i64, 0, 4)?;
        fn rows<const N: usize>(w: &str, rows: &[(u32, [f32; N])], nv: usize) -> Result<()> {
            for (j, (v, x)) in rows.iter().enumerate() {
                finite(&format_args!("{w}: offset {j}").to_string_if(x), "value", x)?;
                ensure!(
                    (*v as usize) < nv,
                    "{w}: offset {j}: vertex index {v} is not a valid vertex index (the model has {nv} vertices)"
                );
            }
            Ok(())
        }
        match &mo.offsets {
            Offsets::Vertex(o) => rows(w, o, nv)?,
            Offsets::Uv(_, o) => rows(w, o, nv)?,
            Offsets::Group(o) | Offsets::Flip(o) => {
                for (j, (m, ratio)) in o.iter().enumerate() {
                    let ww = &format!("{w}: offset {j}");
                    index(ww, "morph", *m, "morph", nmo, false)?;
                    ensure!(*m != i as i32, "{ww}: a morph cannot refer to itself");
                    finite(ww, "ratio", &[*ratio])?;
                }
            }
            Offsets::Bone(o) => {
                for (j, (b, t, q)) in o.iter().enumerate() {
                    let ww = &format!("{w}: offset {j}");
                    index(ww, "bone", *b, "bone", nb, false)?;
                    finite(ww, "translation", t)?;
                    finite(ww, "rotation quaternion", q)?;
                }
            }
            Offsets::Material(o) => {
                for (j, m) in o.iter().enumerate() {
                    let ww = &format!("{w}: offset {j}");
                    index(ww, "material", m.index, "material", nmat, true)?;
                    finite(ww, "diffuse", &m.diffuse)?;
                    finite(ww, "specular", &m.specular)?;
                    finite(ww, "ambient", &m.ambient)?;
                    finite(ww, "edge_color", &m.edge_color)?;
                    finite(ww, "texture", &m.texture)?;
                    finite(ww, "sphere", &m.sphere)?;
                    finite(ww, "toon", &m.toon)?;
                    finite(ww, "shininess", &[m.shininess])?;
                    finite(ww, "edge_size", &[m.edge_size])?;
                }
            }
            Offsets::Impulse(o) => {
                for (j, m) in o.iter().enumerate() {
                    let ww = &format!("{w}: offset {j}");
                    index(ww, "rigid body", m.body, "rigid body", nbody, false)?;
                    finite(ww, "velocity", &m.velocity)?;
                    finite(ww, "torque", &m.torque)?;
                }
            }
        }
        Ok(())
    }
}

/// The text of a message's subject, made only when the values will fail (a morph has tens of thousands of rows).
trait ToStringIf {
    fn to_string_if(&self, x: &[f32]) -> String;
}

impl ToStringIf for std::fmt::Arguments<'_> {
    fn to_string_if(&self, x: &[f32]) -> String {
        if x.iter().all(|v| v.is_finite()) { String::new() } else { self.to_string() }
    }
}

fn joint_vectors(j: &Joint) -> [(&'static str, &[f32; 3]); 8] {
    [
        ("pos", &j.pos),
        ("rot", &j.rot),
        ("move_lo", &j.move_lo),
        ("move_hi", &j.move_hi),
        ("rot_lo", &j.rot_lo),
        ("rot_hi", &j.rot_hi),
        ("spring_move", &j.spring_move),
        ("spring_rot", &j.spring_rot),
    ]
}

// ============================================================================================================= writer

struct Writer {
    o: Vec<u8>,
    utf8: bool,
    sizes: [usize; 6],
}

impl Writer {
    fn i32(&mut self, v: i32) {
        self.o.extend_from_slice(&v.to_le_bytes());
    }

    fn f(&mut self, v: &[f32]) {
        for x in v {
            self.o.extend_from_slice(&x.to_le_bytes());
        }
    }

    fn text(&mut self, s: &str) {
        if self.utf8 {
            self.i32(s.len() as i32);
            self.o.extend_from_slice(s.as_bytes());
        } else {
            let at = self.o.len();
            self.i32(0);
            for u in s.encode_utf16() {
                self.o.extend_from_slice(&u.to_le_bytes());
            }
            let n = (self.o.len() - at - 4) as i32;
            self.o[at..at + 4].copy_from_slice(&n.to_le_bytes());
        }
    }

    fn index(&mut self, which: usize, v: i32) {
        self.o.extend_from_slice(&v.to_le_bytes()[..self.sizes[which]]);
    }

    fn offsets(&mut self, offsets: &Offsets) {
        match offsets {
            Offsets::Vertex(o) => {
                for (v, x) in o {
                    self.index(0, *v as i32);
                    self.f(x);
                }
            }
            Offsets::Uv(_, o) => {
                for (v, x) in o {
                    self.index(0, *v as i32);
                    self.f(x);
                }
            }
            Offsets::Group(o) | Offsets::Flip(o) => {
                for (m, ratio) in o {
                    self.index(MORPH, *m);
                    self.f(&[*ratio]);
                }
            }
            Offsets::Bone(o) => {
                for (b, t, q) in o {
                    self.index(BONE, *b);
                    self.f(t);
                    self.f(q);
                }
            }
            Offsets::Material(o) => {
                for m in o {
                    self.index(MAT, m.index);
                    self.o.push(m.add as u8);
                    self.f(&m.floats());
                }
            }
            Offsets::Impulse(o) => {
                for m in o {
                    self.index(BODY, m.body);
                    self.o.push(m.local as u8);
                    self.f(&m.velocity);
                    self.f(&m.torque);
                }
            }
        }
    }
}

/// The smallest index sizes of a model: vertex, texture, material, bone, morph, body.
fn index_sizes(m: &Model) -> [usize; 6] {
    let nv = m.vertices.len();
    let small = |n: usize| if n <= 127 { 1 } else if n <= 32767 { 2 } else { 4 };
    [
        if nv <= 255 { 1 } else if nv <= 65535 { 2 } else { 4 },
        small(m.textures.len()),
        small(m.materials.len()),
        small(m.bones.len()),
        small(m.morphs.len()),
        small(m.bodies.len()),
    ]
}

/// The model as PMX bytes, checked first ([`Model::validate`]).
pub fn to_bytes(m: &Model) -> Result<Vec<u8>> {
    m.validate(false)?;
    let v = &m.vertices;
    let sizes = index_sizes(m);
    let mut w = Writer { o: Vec::with_capacity(v.len() * 72 + m.faces.len() * 4 + 4096), utf8: m.utf8, sizes };
    w.o.extend_from_slice(b"PMX ");
    w.f(&[if m.v21 { 2.1 } else { 2.0 }]);
    w.o.extend_from_slice(&[8, m.utf8 as u8, m.add_uv_count as u8]);
    w.o.extend(sizes.iter().map(|&s| s as u8));
    for s in [&m.name, &m.name_en, &m.comment, &m.comment_en] {
        w.text(s);
    }
    w.i32(v.len() as i32);
    let mut sdef = v.sdef.iter();
    for i in 0..v.len() {
        w.f(&v.pos[i]);
        w.f(&v.normal[i]);
        w.f(&v.uv[i]);
        w.f(v.add_uv[i * m.add_uv_count..(i + 1) * m.add_uv_count].as_flattened());
        let k = v.kind[i];
        w.o.push(k as u8);
        for &b in &v.bones[i][..k.bones()] {
            w.index(BONE, b);
        }
        match k {
            Kind::Bdef1 => {}
            Kind::Bdef2 => w.f(&v.weights[i][..1]),
            Kind::Bdef4 | Kind::Qdef => w.f(&v.weights[i]),
            Kind::Sdef => {
                w.f(&v.weights[i][..1]);
                if let Some((_, c)) = sdef.next() {
                    w.f(c.as_flattened());
                }
            }
        }
        w.f(&[v.edge_scale[i]]);
    }
    w.i32(m.faces.len() as i32);
    for &i in &m.faces {
        w.index(0, i as i32);
    }
    w.i32(m.textures.len() as i32);
    for t in &m.textures {
        w.text(t);
    }
    w.i32(m.materials.len() as i32);
    for t in &m.materials {
        w.text(&t.name);
        w.text(&t.name_en);
        w.f(&t.diffuse);
        w.f(&t.specular);
        w.f(&[t.shininess]);
        w.f(&t.ambient);
        let flags = [
            t.double_sided,
            t.ground_shadow,
            t.self_shadow_map,
            t.self_shadow,
            t.edge,
            t.vertex_color,
            t.point_draw,
            t.line_draw,
        ];
        w.o.push(flags.iter().enumerate().map(|(i, &f)| (f as u8) << i).sum());
        w.f(&t.edge_color);
        w.f(&[t.edge_size]);
        w.index(TEX, t.texture);
        w.index(TEX, t.sphere_texture);
        w.o.extend_from_slice(&[t.sphere_mode, t.toon_shared as u8]);
        if t.toon_shared {
            w.o.push(t.toon as u8);
        } else {
            w.index(TEX, t.toon);
        }
        w.text(&t.memo);
        w.i32(t.index_count as i32);
    }
    w.i32(m.bones.len() as i32);
    for b in &m.bones {
        write_bone(&mut w, b);
    }
    w.i32(m.morphs.len() as i32);
    for mo in &m.morphs {
        w.text(&mo.name);
        w.text(&mo.name_en);
        w.o.extend_from_slice(&[mo.panel, mo.offsets.code()]);
        w.i32(mo.offsets.len() as i32);
        w.offsets(&mo.offsets);
    }
    w.i32(m.frames.len() as i32);
    for f in &m.frames {
        w.text(&f.name);
        w.text(&f.name_en);
        w.o.push(f.special as u8);
        w.i32(f.items.len() as i32);
        for item in &f.items {
            let (kind, which, i) = match *item {
                Item::Bone(i) => (0, BONE, i),
                Item::Morph(i) => (1, MORPH, i),
            };
            w.o.push(kind);
            w.index(which, i);
        }
    }
    w.i32(m.bodies.len() as i32);
    for b in &m.bodies {
        w.text(&b.name);
        w.text(&b.name_en);
        w.index(BONE, b.bone);
        w.o.push(b.group);
        w.o.extend_from_slice(&b.mask.to_le_bytes());
        w.o.push(b.shape);
        w.f(&b.size);
        w.f(&b.pos);
        w.f(&b.rot);
        w.f(&[b.mass, b.linear_damping, b.angular_damping, b.restitution, b.friction]);
        w.o.push(b.mode);
    }
    w.i32(m.joints.len() as i32);
    for j in &m.joints {
        w.text(&j.name);
        w.text(&j.name_en);
        w.o.push(j.kind);
        w.index(BODY, j.body_a);
        w.index(BODY, j.body_b);
        for (_, x) in joint_vectors(j) {
            w.f(x);
        }
    }
    if m.v21 {
        w.i32(0); // soft bodies: none
    }
    Ok(w.o)
}

fn write_bone(w: &mut Writer, b: &Bone) {
    w.text(&b.name);
    w.text(&b.name_en);
    w.f(&b.pos);
    w.index(BONE, b.parent);
    w.i32(b.layer);
    let grant = b.grant.as_ref();
    let flags = [
        (0, matches!(b.tail, Tail::Bone(_))),
        (1, b.rotatable),
        (2, b.movable),
        (3, b.visible),
        (4, b.controllable),
        (5, b.ik.is_some()),
        (8, grant.is_some_and(|g| g.rotate)),
        (9, grant.is_some_and(|g| g.shift)),
        (10, b.fixed_axis.is_some()),
        (11, b.local_axes.is_some()),
        (12, b.after_physics),
        (13, b.ext_parent.is_some()),
    ];
    let flags: u16 = flags.iter().map(|&(bit, on)| (on as u16) << bit).sum();
    w.o.extend_from_slice(&flags.to_le_bytes());
    match b.tail {
        Tail::Bone(t) => w.index(BONE, t),
        Tail::Offset(o) => w.f(&o),
    }
    if let Some(g) = grant.filter(|g| g.rotate || g.shift) {
        w.index(BONE, g.parent);
        w.f(&[g.ratio]);
    }
    if let Some(a) = &b.fixed_axis {
        w.f(a);
    }
    if let Some((x, z)) = &b.local_axes {
        w.f(x);
        w.f(z);
    }
    if let Some(e) = b.ext_parent {
        w.i32(e);
    }
    if let Some(ik) = &b.ik {
        w.index(BONE, ik.target);
        w.i32(ik.loops);
        w.f(&[ik.angle]);
        w.i32(ik.links.len() as i32);
        for l in &ik.links {
            w.index(BONE, l.bone);
            w.o.push(l.limit.is_some() as u8);
            if let Some((lo, hi)) = &l.limit {
                w.f(lo);
                w.f(hi);
            }
        }
    }
}

/// The model, checked, into the file `path`.
pub fn write(m: &Model, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    std::fs::write(path, to_bytes(m)?).with_context(|| format!("{}", path.display()))
}
