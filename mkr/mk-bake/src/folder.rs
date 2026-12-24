//! A bake as a `.bake` folder: bake.json, bake.bin, lit.bin, the view's tables, its images under their numbers.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use mk_base::aside::Aside;
use mkr_rig::bakerows::clipwalk::Clip;
use rayon::prelude::*;
use serde::{Serialize, Serializer};
use serde_json::Value;

use crate::{Bake, forms};

/// Copies a file, its blocks shared where the filesystem can.
fn clone(from: &Path, to: &Path) -> Result<()> {
    fs::copy(from, to).map(|_| ()).with_context(|| format!("copying {} to {}", from.display(), to.display()))
}

/// An image's file name in the folder: its number among them, its name in plain letters.
fn image_name(i: usize, name: &str, file: &str) -> String {
    let ok = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
    let mut plain = String::new();
    let mut before = true;
    for c in name.chars() {
        if ok(c) || before {
            plain.push(if ok(c) { c } else { '_' });
        }
        before = ok(c);
    }
    let plain = plain.trim_matches(['.', '_']);
    let stem = Path::new(if plain.is_empty() { "image" } else { plain }).file_stem().and_then(|s| s.to_str()).unwrap_or("image").to_owned();
    let ext = Path::new(file).extension().and_then(|e| e.to_str()).map_or(String::new(), |e| format!(".{e}"));
    format!("images/{i:03}_{stem}{ext}")
}

/// The clip search's record, in the bake's folder.
pub(crate) const CLIP: &str = "clip.json";

/// clip.json's text.
pub(crate) fn clip_text(clip: &Clip) -> Vec<u8> {
    format!("{}\n", clip.json("clip.reach.npz")).into_bytes()
}

/// A document with another value at a path of its keys (None: as it is): a large film's takes half a gigabyte to copy.
struct With<'a> {
    of: &'a Value,
    path: Option<&'a [&'a str]>,
    is: &'a Value,
}

impl Serialize for With<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        let (Some(path), Value::Object(all)) = (self.path, self.of) else { return self.of.serialize(s) };
        let Some((key, path)) = path.split_first() else { return self.is.serialize(s) };
        s.collect_map(all.iter().map(|(k, of)| (k, With { of, path: (k == key).then_some(path), is: self.is })))
    }
}

impl Bake {
    /// Writes the bake as the folder `dir`, replacing it whole. The images a part drew or packed come along; one that is a
    /// file of its own (an asset's, the project's) stays where it is. What the clip search found goes beside it.
    pub fn write(&self, dir: &Path, aside: &mut Aside) -> Result<()> {
        let part = aside.of(dir)?;
        fs::create_dir_all(part.join("images"))?;
        let mut named = self.doc["lit"]["images"].clone();
        let mut images = Vec::new();
        for (i, (name, r)) in named.as_object_mut().into_iter().flatten().enumerate() {
            let packed = r.as_object_mut().and_then(|r| r.remove("packed")).is_some_and(|p| p == true);
            let Some(file) = r["file"].as_str().filter(|_| packed).map(str::to_owned) else { continue };
            let name = image_name(i, name, &file);
            images.push((file, part.join(&name)));
            r["file"] = Value::from(name);
        }
        let put = |name: &str, bytes: &[u8]| -> Result<()> {
            fs::File::create(part.join(name))?.write_all(bytes).with_context(|| format!("{}: {name}", part.display()))
        };
        let mut jobs: Vec<Box<dyn Fn() -> Result<()> + Sync + Send>> = vec![
            Box::new(|| {
                let mut to = BufWriter::with_capacity(1 << 20, fs::File::create(part.join("bake.json"))?);
                serde_json::to_writer(&mut to, &With { of: &self.doc, path: Some(&["lit", "images"]), is: &named })?;
                Ok(to.flush()?)
            }),
            Box::new(|| put("bake.bin", bytemuck::cast_slice(&self.bin))),
            Box::new(|| put("lit.bin", bytemuck::cast_slice(&self.lit))),
        ];
        jobs.extend(self.files.iter().map(|(n, b)| Box::new(move || put(n, b)) as Box<dyn Fn() -> Result<()> + Sync + Send>));
        jobs.extend(images.iter().map(|(from, to)| Box::new(move || clone(Path::new(from), to)) as Box<dyn Fn() -> Result<()> + Sync + Send>));
        if let Some(c) = &self.clip {
            jobs.push(Box::new(|| put(CLIP, &clip_text(c))));
            jobs.push(Box::new(|| put("clip.reach.npz", &c.reach_npz())));
            jobs.push(Box::new(|| forms::write(&part.join(forms::NAME), &self.forms, Some(&dir.join(forms::NAME)))));
        }
        jobs.par_iter().try_for_each(|j| j())?;
        Ok(())
    }
}
