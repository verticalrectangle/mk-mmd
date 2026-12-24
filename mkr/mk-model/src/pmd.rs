//! PMD files (MMD's older model format), read as the PMX model they stand for (`pmx::Model`).
//!
//! Layout (little endian; texts are zero-ended cp932 in fields of a fixed width): `Pmd`, f32 version, name (20), comment
//! (256); u32 vertices (position, normal, uv, 2 u16 bones, u8 percent of the first, u8 1: no edge); u32 face corners
//! (u16); u32 materials (diffuse and alpha, shininess, specular, ambient, i8 toon, u8 edge, u32 corners, texture (20));
//! u16 bones (name (20), u16 parent, u16 tail, u8 type, u16 a number the type reads, position); u16 IK chains (bone,
//! target, u8 links, u16 loops, f32 angle, u16 links); u16 morphs (name (20), u32 count, u8 panel, u32 vertex and
//! offset each: the first morph lists the vertices the others move, by their place in it); the display frames. Then,
//! in later files only: English names, ten toon names (100 each), rigid bodies, joints.
//!
//! What a PMX says in fields of its own a PMD leaves to its reader; how this one answers was found from ten recorded
//! models and four made for it, never from the source of an importer. Bones in the PMX's order, morphs and bodies as they
//! come; grade A but for the weights (within 6e-8).

use std::collections::HashMap;

use anyhow::{Context, Result, bail, ensure};
use mk_base::cp932::text;

use crate::pmx::{
    Body, Bone, Frame, Grant, Ik, IkLink, Item, Joint, Kind, Material, Model, Morph, Offsets, Tail, Vertices,
};

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let b = self.d.get(self.p..).and_then(|d| d.get(..n));
        let b = b.with_context(|| format!("truncated or corrupt PMD data near byte {}: {n} more bytes expected", self.p))?;
        self.p += n;
        Ok(b)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into()?)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn f1(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    fn f<const N: usize>(&mut self) -> Result<[f32; N]> {
        let mut o = [0.0; N];
        for x in &mut o {
            *x = self.f1()?;
        }
        Ok(o)
    }

    fn text(&mut self, width: usize) -> Result<String> {
        Ok(text(self.take(width)?))
    }

    /// An index of 16 bits; 65535 is none.
    fn index(&mut self) -> Result<i32> {
        Ok(self.u16()? as i16 as i32)
    }

    /// `n` items of at least `size` bytes each; more than the file can hold is corrupt.
    fn list<T>(&mut self, n: usize, size: usize, mut item: impl FnMut(&mut Self) -> Result<T>) -> Result<Vec<T>> {
        ensure!(n * size <= self.d.len() - self.p, "corrupt PMD data: implausible item count {n} at byte {}", self.p);
        (0..n).map(|_| item(self)).collect()
    }

    fn done(&self) -> bool {
        self.p >= self.d.len()
    }
}


/// A PMD file's bytes as a model.
pub fn from_bytes(data: &[u8]) -> Result<Model> {
    ensure!(data.starts_with(b"Pmd"), "not a PMD file (bad signature)");
    let mut r = Reader { d: data, p: 3 };
    r.f1()?;
    let mut m = Model { name: r.text(20)?, comment: r.text(256)?, ..Model::default() };

    let n = r.u32()? as usize;
    m.vertices = vertices(&mut r, n)?;
    let n = r.u32()? as usize;
    m.faces = r.list(n, 2, |r| Ok(r.u16()? as u32))?;
    let n = r.u32()? as usize;
    let raw = r.list(n, 70, material)?;
    let n = r.u16()? as usize;
    let mut kinds = Vec::with_capacity(n);
    m.bones = r.list(n, 39, |r| {
        let (name, parent, tail, kind, number) = (r.text(20)?, r.index()?, r.index()?, r.u8()?, r.u16()?);
        kinds.push((kind, tail, number));
        Ok(Bone { name, parent, pos: r.f()?, ..Bone::default() })
    })?;
    bones(&mut m.bones, &kinds);
    layers(&mut m.bones, &kinds);
    let n = r.u16()? as usize;
    let chains = r.list(n, 11, |r| {
        let (bone, target, links) = (r.u16()? as usize, r.index()?, r.u8()? as usize);
        let (loops, angle) = (r.u16()? as i32, 4.0 * r.f1()?);
        Ok((bone, target, loops, angle, r.list(links, 2, |r| r.index())?))
    })?;
    for (bone, target, loops, angle, links) in chains {
        let link = |b: i32| IkLink { bone: b, limit: knee(&m.bones, b) };
        let ik = Ik { target, loops, angle, links: links.into_iter().map(link).collect() };
        m.bones.get_mut(bone).context("corrupt PMD data: an IK chain of a bone past the list")?.ik = Some(ik);
    }
    morphs(&mut r, &mut m)?;
    frames(&mut r, &mut m)?;

    let mut toons: Vec<String> = (0..10).map(toon_name).collect();
    if !r.done() && r.u8()? != 0 {
        english(&mut r, &mut m)?;
    }
    if !r.done() {
        toons = r.list(10, 100, |r| r.text(100))?;
    }
    materials(&mut m, raw, &toons);
    if !r.done() {
        physics(&mut r, &mut m)?;
    }
    Ok(m)
}

fn vertices(r: &mut Reader, n: usize) -> Result<Vertices> {
    ensure!(n * 38 <= r.d.len() - r.p, "corrupt PMD data: implausible item count {n} at byte {}", r.p);
    let mut v = Vertices::default();
    for _ in 0..n {
        v.pos.push(r.f()?);
        v.normal.push(r.f()?);
        v.uv.push(r.f()?);
        let (a, b, w, bare) = (r.index()?, r.index()?, r.u8()?, r.u8()?);
        let w = w as f32 / 100.0;
        v.kind.push(Kind::Bdef2);
        v.bones.push([a, b, -1, -1]);
        v.weights.push([w, 1.0 - w, 0.0, 0.0]);
        v.edge_scale.push(if bare == 0 { 1.0 } else { 0.0 });
    }
    Ok(v)
}

/// A material as the file has it: its toon's number and its texture's text beside what is the same in a PMX.
fn material(r: &mut Reader) -> Result<(Material, i8, String)> {
    let diffuse = r.f()?;
    let shininess = r.f1()?;
    let m = Material { diffuse, shininess, specular: r.f()?, ambient: r.f()?, ..Material::default() };
    let (toon, edge, index_count) = (r.u8()? as i8, r.u8()? != 0, r.u32()? as usize);
    Ok((Material { edge, index_count, ..m }, toon, r.text(20)?))
}

fn toon_name(i: usize) -> String {
    format!("toon{:02}.bmp", i + 1)
}

fn materials(m: &mut Model, raw: Vec<(Material, i8, String)>, toons: &[String]) {
    let mut at = HashMap::new();
    let mut textures = Vec::new();
    let mut place = |t: &str| {
        *at.entry(t.to_string()).or_insert_with(|| {
            textures.push(t.to_string());
            textures.len() as i32 - 1
        })
    };
    for (i, (mut x, toon, files)) in raw.into_iter().enumerate() {
        x.name = format!("材質{}", i + 1);
        x.name_en = format!("Material{}", i + 1);
        x.double_sided = x.diffuse[3] < 1.0;
        x.ground_shadow = x.edge;
        // the alpha that asks for a surface without shadows on it
        (x.self_shadow, x.self_shadow_map) = (x.diffuse[3] != 0.98, x.diffuse[3] != 0.98);
        // `texture*sphere`, either alone, and nothing after a sphere that comes first
        let end = |f: &str| f.rsplit_once('.').map(|e| e.1.to_ascii_lowercase());
        let is_sphere = |f: &str| matches!(end(f).as_deref(), Some("sph" | "spa"));
        let (first, second) = files.split_once('*').unwrap_or((&files, ""));
        let (texture, sphere) = if is_sphere(first) { ("", first) } else { (first, second) };
        if !texture.is_empty() {
            x.texture = place(texture);
        }
        if !sphere.is_empty() {
            x.sphere_texture = place(sphere);
            x.sphere_mode = if end(sphere).as_deref() == Some("spa") { 2 } else { 1 };
        }
        // a toon under one of the usual names is that one of the shared ten, whatever its place in the list
        if let Some(t) = usize::try_from(toon).ok().and_then(|i| toons.get(i)) {
            let shared = (0..10).find(|i| *t == toon_name(*i));
            x.toon_shared = shared.is_some();
            x.toon = shared.map_or_else(|| place(t), |i| i as i32);
        }
        m.materials.push(x);
    }
    m.textures = textures;
}

/// What a bone's type says of it: its tail, what it takes of another's turn, whether a person may move it.
fn bones(bones: &mut [Bone], kinds: &[(u8, i32, u16)]) {
    let at: Vec<[f32; 3]> = bones.iter().map(|b| b.pos).collect();
    for (b, &(kind, tail, number)) in bones.iter_mut().zip(kinds) {
        b.tail = Tail::Bone(if tail == 0 { -1 } else { tail });
        b.movable = matches!(kind, 1 | 2);
        b.visible = !matches!(kind, 6 | 7 | 9);
        let take = |parent: i32, ratio: f32| Some(Grant { rotate: true, shift: false, parent, ratio });
        match kind {
            5 => b.grant = take(number as i16 as i32, 1.0),
            8 => {
                let to = usize::try_from(tail).ok().and_then(|t| at.get(t));
                b.fixed_axis = to.map(|t| {
                    let d: [f32; 3] = std::array::from_fn(|k| t[k] - b.pos[k]);
                    // the length in 64 bits, the shares in 32: the last bit of the tip shows it
                    let l = d.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt();
                    if l > 0.0 { d.map(|x| x * (1.0 / l as f32)) } else { d }
                });
                b.tail = Tail::Bone(-1);
            }
            9 => {
                b.grant = take(tail, number as i16 as f32 / 100.0);
                b.tail = Tail::Bone(-1);
            }
            _ => {}
        }
    }
}

/// The order the bones turn in: IK after the plain ones, what follows another's turn after that, and none before its
/// parent.
fn layers(bones: &mut [Bone], kinds: &[(u8, i32, u16)]) {
    let own = |i: usize| match kinds[i].0 {
        2 => 1,
        5 => 2,
        _ => 0,
    };
    for i in 0..bones.len() {
        let mut most = own(i);
        let mut at = i;
        // as many steps as there are bones: a loop of parents ends too
        for _ in 0..bones.len() {
            let Some(p) = usize::try_from(bones[at].parent).ok().filter(|p| *p < bones.len()) else { break };
            most = most.max(own(p));
            at = p;
        }
        bones[i].layer = most;
    }
}

/// A knee bends one way only.
fn knee(bones: &[Bone], b: i32) -> Option<([f32; 3], [f32; 3])> {
    let b = bones.get(usize::try_from(b).ok()?)?;
    let pi = std::f32::consts::PI;
    ["左ひざ", "右ひざ"].contains(&&*b.name).then_some(([-pi, 0.0, 0.0], [-pi / 360.0, 0.0, 0.0]))
}

fn morphs(r: &mut Reader, m: &mut Model) -> Result<()> {
    let n = r.u16()? as usize;
    let mut base: Vec<u32> = Vec::new();
    for _ in 0..n {
        let (name, n, panel) = (r.text(20)?, r.u32()? as usize, r.u8()?);
        let moved = r.list(n, 16, |r| Ok((r.u32()?, r.f::<3>()?)))?;
        if panel == 0 {
            base = moved.into_iter().map(|o| o.0).collect();
            continue;
        }
        let mut offsets = Vec::with_capacity(n);
        for (i, by) in moved {
            let Some(&v) = base.get(i as usize) else { bail!("corrupt PMD data: morph {name:?} moves vertex {i} of {}", base.len()) };
            offsets.push((v, by));
        }
        m.morphs.push(Morph { name, name_en: String::new(), panel, offsets: Offsets::Vertex(offsets) });
    }
    Ok(())
}

fn frames(r: &mut Reader, m: &mut Model) -> Result<()> {
    let special = |name: &str, name_en: &str, items| Frame { name: name.into(), name_en: name_en.into(), special: true, items };
    let n = r.u8()? as usize;
    // the first morph is the base's
    let shown = r.list(n, 2, |r| Ok(Item::Morph(r.u16()? as i32 - 1)))?;
    let root = if m.bones.is_empty() { Vec::new() } else { vec![Item::Bone(0)] };
    m.frames = vec![special("Root", "Root", root), special("表情", "Exp", shown)];
    let n = r.u8()? as usize;
    for name in r.list(n, 50, |r| r.text(50))? {
        m.frames.push(Frame { name: name.trim_end_matches('\n').into(), ..Frame::default() });
    }
    let n = r.u32()? as usize;
    let mut shown = std::collections::HashSet::new();
    for (bone, frame) in r.list(n, 3, |r| Ok((r.u16()? as i32, r.u8()? as usize)))? {
        // the first frame that lists a bone has it
        if !shown.insert(bone) {
            continue;
        }
        // frames count from 1; 0 is the centre's
        if let Some(f) = m.frames.get_mut(frame + 1).filter(|_| frame > 0) {
            f.items.push(Item::Bone(bone));
        }
    }
    Ok(())
}

fn english(r: &mut Reader, m: &mut Model) -> Result<()> {
    m.name_en = r.text(20)?;
    m.comment_en = r.text(256)?;
    for b in &mut m.bones {
        b.name_en = r.text(20)?;
    }
    for x in &mut m.morphs {
        x.name_en = r.text(20)?;
    }
    for f in &mut m.frames[2..] {
        f.name_en = r.text(50)?;
    }
    Ok(())
}

fn physics(r: &mut Reader, m: &mut Model) -> Result<()> {
    let n = r.u32()? as usize;
    let bones = &m.bones;
    m.bodies = r.list(n, 83, |r| {
        let (name, bone) = (r.text(20)?, r.index()?);
        let (group, mask, shape, size) = (r.u8()?, r.u16()?, r.u8()?, r.f()?);
        // its place is told from its bone, the first bone for one that has none
        let from = bones.get(bone.max(0) as usize).map_or([0.0; 3], |b| b.pos);
        let by: [f32; 3] = r.f()?;
        let pos = std::array::from_fn(|k| from[k] + by[k]);
        Ok(Body {
            name,
            name_en: String::new(),
            bone,
            group,
            mask,
            shape,
            size,
            pos,
            rot: r.f()?,
            mass: r.f1()?,
            linear_damping: r.f1()?,
            angular_damping: r.f1()?,
            restitution: r.f1()?,
            friction: r.f1()?,
            mode: r.u8()?,
        })
    })?;
    let n = r.u32()? as usize;
    m.joints = r.list(n, 124, |r| {
        Ok(Joint {
            name: r.text(20)?,
            name_en: String::new(),
            kind: 0,
            body_a: r.u32()? as i32,
            body_b: r.u32()? as i32,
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
    Ok(())
}
