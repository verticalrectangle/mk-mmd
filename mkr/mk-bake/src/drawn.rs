//! Pictures no file holds, that a part drew or a packed part brought: mkr reads a bake's images from files, so each is
//! kept under the hash of what it shows.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, Result};
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ExtendedColorType, ImageEncoder};
use mk_scene::part::{Picture, Pixels};

/// The picture's file in the folder `store`, written when it is not there.
pub fn file(p: &Picture, store: &Path) -> Result<PathBuf> {
    // in a file a number is a whole one: 16 bits hold what 32 float bits show
    let deep: Vec<u16>;
    let (bytes, color): (&[u8], _) = match &p.pixels {
        Pixels::Bytes(b) => (b.as_flattened(), ExtendedColorType::Rgba8),
        Pixels::Floats(f) => {
            deep = f.as_flattened().iter().map(|x| (x.clamp(0.0, 1.0) * 65535.0).round_ties_even() as u16).collect();
            (bytemuck::cast_slice(&deep), ExtendedColorType::Rgba16)
        }
        Pixels::File(bytes, kind) => return keep(store, blake3::hash(bytes), kind, |out| Ok(out.write_all(bytes)?)),
    };
    let mut h = blake3::Hasher::new();
    h.update(bytemuck::cast_slice(&p.size));
    h.update(&[u8::from(color == ExtendedColorType::Rgba16)]);
    h.update(bytes);
    keep(store, h.finalize(), "png", |out| {
        Ok(PngEncoder::new_with_quality(out, CompressionType::Fast, FilterType::Sub).write_image(bytes, p.size[0], p.size[1], color)?)
    })
}

/// The file of this hash and kind in `store`, written whole by `write` or not at all.
fn keep(store: &Path, hash: blake3::Hash, kind: &str, write: impl FnOnce(&mut BufWriter<fs::File>) -> Result<()>) -> Result<PathBuf> {
    let path = store.join(format!("{}.{kind}", &hash.to_hex()[..32]));
    if path.is_file() {
        return Ok(path);
    }
    let make = || -> Result<()> {
        fs::create_dir_all(store)?;
        // two parts may draw the same picture at once: each writes a file of its own
        static WRITTEN: AtomicU32 = AtomicU32::new(0);
        let part = path.with_extension(format!("{}-{}.part", std::process::id(), WRITTEN.fetch_add(1, Ordering::Relaxed)));
        let mut out = BufWriter::new(fs::File::create(&part)?);
        write(&mut out)?;
        out.into_inner().map_err(|e| e.into_error())?;
        Ok(fs::rename(&part, &path)?)
    };
    make().with_context(|| format!("a drawn picture to {}", path.display()))?;
    Ok(path)
}
