//! The four stems of a song window, separated once and kept.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use mk_base::npz::{Array, Data, read_npz, write_npz};
use sha2::{Digest, Sha256};

use super::demucs;
use super::signal::Stereo;

/// What a separation gives, in the network's order.
pub struct Stems(pub [Stereo; 4]);

impl Stems {
    pub const NAMES: [&str; 4] = ["drums", "bass", "other", "vocals"];

    pub fn get(&self, name: &str) -> Option<&Stereo> {
        Self::NAMES.iter().position(|n| *n == name).map(|i| &self.0[i])
    }
}

/// Where the stems of a window are kept: named by the hash of its samples, so another cut of the song is another file.
fn path_of(mix: &Stereo, cache: &Path) -> PathBuf {
    let mut h = Sha256::new();
    for side in mix {
        h.update(bytemuck::cast_slice::<f32, u8>(side));
    }
    let hex: String = h.finalize().iter().take(10).map(|b| format!("{b:02x}")).collect();
    cache.join(format!("stems-{hex}.npz"))
}

/// The stems of a window when they are kept.
pub fn cached(mix: &Stereo, cache: &Path) -> Result<Option<Stems>> {
    let path = path_of(mix, cache);
    if !path.exists() {
        return Ok(None);
    }
    let mut z = read_npz(&path)?;
    let mut stem = |name: &str| -> Result<Stereo> {
        let Some(Array { shape, data: Data::F32(mut left) }) = z.remove(name) else {
            anyhow::bail!("{}: no stem '{name}'", path.display());
        };
        anyhow::ensure!(shape.len() == 2 && shape[0] == 2, "{}: stem '{name}' is not stereo", path.display());
        let right = left.split_off(shape[1]);
        Ok([left, right])
    };
    let [a, b, c, d] = Stems::NAMES;
    Ok(Some(Stems([stem(a)?, stem(b)?, stem(c)?, stem(d)?])))
}

/// The stems of a window: kept ones, else separated now and kept.
pub fn stems(mix: &Stereo, cache: &Path) -> Result<Stems> {
    if let Some(st) = cached(mix, cache)? {
        return Ok(st);
    }
    let st = Stems(demucs::separate(mix)?);
    std::fs::create_dir_all(cache).with_context(|| cache.display().to_string())?;
    let arrays: Vec<(&str, Array)> = Stems::NAMES
        .into_iter()
        .zip(&st.0)
        .map(|(n, s)| (n, Array::new([2, s[0].len()], [&s[0][..], &s[1]].concat())))
        .collect();
    write_npz(&path_of(mix, cache), arrays.iter().map(|(n, a)| (*n, a)), false)?;
    Ok(st)
}
