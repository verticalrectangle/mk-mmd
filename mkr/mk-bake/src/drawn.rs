//! Pictures no file holds, that a part drew or a packed part brought: mkr reads a bake's images from files, so each is
//! kept under the hash of what it shows.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use anyhow::{Context, Result};
use mk_base::picture::Samples;
use mk_scene::part::{Picture, Pixels};

/// The picture's file in the folder `store`, written when it is not there.
pub fn file(p: &Picture, store: &Path) -> Result<PathBuf> {
    let drawn = match &p.pixels {
        Pixels::Bytes(b) => Samples::bytes(p.size, b),
        Pixels::Floats(f) => Samples::floats(p.size, f),
        Pixels::Packed(png, hash) => return keep(store, blake3::Hash::from_bytes(*hash), "png", |out| Ok(out.write_all(png)?)),
        Pixels::File(bytes, kind) => return keep(store, blake3::hash(bytes), kind, |out| Ok(out.write_all(bytes)?)),
    };
    keep(store, drawn.hash(), "png", |out| Ok(out.write_all(&drawn.png()?)?))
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
